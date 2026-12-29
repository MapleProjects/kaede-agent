//! Tools de sistema que faltaban y costaban muchas llamadas.
//!
//! Cada una sustituye una secuencia de comandos que el agente tenía que
//! encadenar a mano. El criterio para añadirlas fue la fricción real medida en
//! sesiones: cuántas llamadas y cuántos tokens costaba llegar al mismo
//! resultado con `bash`.
//!
//! - `sys_probe`     estado del sistema en UNA llamada (disco, RAM, servicios,
//!                   GPU, red, procesos pesados). Sustituye 6-10 comandos.
//! - `service_ctl`   inspeccionar/reiniciar servicios systemd (user y system)
//!                   con verificación de que el binario desplegado es el real.
//! - `port_scan`     quién escucha en qué puerto y qué proceso es.
//! - `file_outline`  estructura de un fichero (símbolos + imports) sin leerlo
//!                   entero: ahorra miles de tokens en ficheros grandes.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

const MAX_OUTLINE_FILE_BYTES: u64 = 32 * 1024 * 1024;
const SYSTEM_CMD_TIMEOUT: Duration = Duration::from_secs(60);

/// Definiciones para el modelo.
pub fn tool_definitions() -> Vec<(&'static str, &'static str, Value)> {
    vec![
        (
            "sys_probe",
            "Estado del sistema en UNA llamada: discos y espacio libre, memoria/swap, servicios \
             systemd caídos, GPU y driver, interfaces de red, y los procesos que más CPU/RAM \
             consumen. Sustituye tener que encadenar df/free/systemctl/lspci/ip/ps a mano.",
            json!({
                "type": "object",
                "properties": {
                    "sections": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["disk", "memory", "services", "gpu", "network", "processes"] },
                        "description": "Secciones a incluir. Por defecto todas."
                    },
                    "top_n": { "type": "integer", "description": "Cuántos procesos listar (default 8)." }
                }
            }),
        ),
        (
            "service_ctl",
            "Inspecciona o controla un servicio systemd (user o system). En `status` verifica \
             además que el binario en ejecución sea el del disco y no uno borrado tras un \
             redeploy (detecta el clásico `(deleted)`).",
            json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Nombre del servicio, p.ej. kaede-agentd" },
                    "action": { "type": "string", "enum": ["status", "restart", "start", "stop", "logs"], "description": "Default status." },
                    "scope": { "type": "string", "enum": ["user", "system"], "description": "Default user." },
                    "lines": { "type": "integer", "description": "Líneas de log para action=logs (default 40)." }
                },
                "required": ["name"]
            }),
        ),
        (
            "port_scan",
            "Muestra qué procesos escuchan en qué puertos TCP/UDP, con el comando completo. \
             Para diagnosticar 'el puerto está ocupado' o 'el servicio no escucha'.",
            json!({
                "type": "object",
                "properties": {
                    "port": { "type": "integer", "description": "Filtrar por puerto concreto." },
                    "protocol": { "type": "string", "enum": ["tcp", "udp", "all"], "description": "Default all." }
                }
            }),
        ),
        (
            "file_outline",
            "Estructura de un fichero sin leerlo entero: imports, símbolos con rango de líneas \
             (`inicio-fin`) y filtro opcional. Soporta Rust, Dart/Flutter, Python, JS/TS, Go, \
             Java/Kotlin, C/C++, Swift, Lua, etc. Úsalo antes de `read_file` en ficheros largos.",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Ruta del fichero (soporta `~/`)." },
                    "filter": { "type": "string", "description": "Filtro opcional (subcadena) sobre nombre o firma del símbolo." },
                    "limit": { "type": "integer", "description": "Máximo de símbolos a mostrar (default 150, sin tope superior)." }
                },
                "required": ["path"]
            }),
        ),
    ]
}

/// Nombres de estas tools.
pub const SYSTEM_TOOLS: &[&str] = &["sys_probe", "service_ctl", "port_scan", "file_outline"];

/// True si el nombre es una tool de sistema.
pub fn is_system_tool(name: &str) -> bool {
    SYSTEM_TOOLS.contains(&name)
}

/// Ejecuta una tool de sistema.
pub async fn call(tool: &str, args: &Value, cwd: &Path) -> Result<String> {
    match tool {
        "sys_probe" => sys_probe(args).await,
        "service_ctl" => service_ctl(args).await,
        "port_scan" => port_scan(args).await,
        "file_outline" => {
            let args = args.clone();
            let cwd = cwd.to_path_buf();
            tokio::task::spawn_blocking(move || file_outline(&args, &cwd))
                .await
                .context("file_outline worker panicked")?
        }
        other => bail!("tool de sistema desconocida: {other}"),
    }
}

/// Ejecuta un comando de solo lectura directamente (sin `systemd-run`) con timeout.
async fn run(cmd: &str, args: &[&str]) -> String {
    let mut command = tokio::process::Command::new(cmd);
    command.args(args).stdin(Stdio::null()).kill_on_drop(true);
    let out = tokio::time::timeout(SYSTEM_CMD_TIMEOUT, command.output()).await;
    match out {
        Ok(Ok(o)) => {
            let stdout = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if stdout.is_empty() {
                String::from_utf8_lossy(&o.stderr).trim().to_string()
            } else {
                stdout
            }
        }
        Ok(Err(e)) => format!("({cmd} no disponible: {e})"),
        Err(_) => format!("({cmd} timeout tras {}s)", SYSTEM_CMD_TIMEOUT.as_secs()),
    }
}

/// Ejecuta un comando de ciclo de vida desacoplado del cgroup del daemon con timeout.
async fn run_detached(cmd: &str, args: &[&str]) -> String {
    let owned: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    let mut command = crate::detach::program_command(cmd, &owned);
    command.stdin(Stdio::null()).kill_on_drop(true);
    let out = tokio::time::timeout(SYSTEM_CMD_TIMEOUT, command.output()).await;
    match out {
        Ok(Ok(o)) => {
            let stdout = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if stdout.is_empty() {
                String::from_utf8_lossy(&o.stderr).trim().to_string()
            } else {
                stdout
            }
        }
        Ok(Err(e)) => format!("({cmd} no disponible: {e})"),
        Err(_) => format!("({cmd} timeout tras {}s)", SYSTEM_CMD_TIMEOUT.as_secs()),
    }
}

async fn sys_probe(args: &Value) -> Result<String> {
    let wanted: Vec<String> = args
        .get("sections")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let want = |s: &str| wanted.is_empty() || wanted.iter().any(|w| w == s);
    let top_n = args.get("top_n").and_then(|v| v.as_u64()).unwrap_or(8) as usize;

    let mut out = String::new();

    if want("disk") {
        out.push_str("## Discos\n");
        out.push_str(&run("df", &["-h", "-x", "tmpfs", "-x", "devtmpfs", "-x", "squashfs"]).await);
        out.push_str("\n\n");
    }

    if want("memory") {
        out.push_str("## Memoria\n");
        out.push_str(&run("free", &["-h"]).await);
        out.push_str("\n\n");
    }

    if want("services") {
        out.push_str("## Servicios systemd (user) con fallo\n");
        let failed = run(
            "systemctl",
            &["--user", "list-units", "--state=failed", "--no-legend", "--no-pager"],
        )
        .await;
        out.push_str(if failed.trim().is_empty() {
            "  (ninguno)\n"
        } else {
            &failed
        });
        out.push('\n');
    }

    if want("gpu") {
        out.push_str("## GPU\n");
        let gpu = run(
            "sh",
            &["-c", "lspci -nn 2>/dev/null | grep -Ei 'vga|3d|display' || echo '(lspci no disponible)'"],
        )
        .await;
        out.push_str(&gpu);
        out.push('\n');
        let drv = run(
            "sh",
            &["-c", "nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo '(sin nvidia-smi)'"],
        )
        .await;
        out.push_str(&drv);
        out.push_str("\n\n");
    }

    if want("network") {
        out.push_str("## Red\n");
        out.push_str(&run("ip", &["-brief", "addr"]).await);
        out.push_str("\n\n");
    }

    if want("processes") {
        out.push_str(&format!("## Top {top_n} procesos por CPU\n"));
        out.push_str(
            &run(
                "ps",
                &[
                    "-eo",
                    "pid,pcpu,pmem,comm",
                    "--sort=-pcpu",
                    "--no-headers",
                ],
            )
            .await
            .lines()
            .take(top_n)
            .collect::<Vec<_>>()
            .join("\n"),
        );
        out.push('\n');
    }

    Ok(out.trim_end().to_string())
}

async fn service_ctl(args: &Value) -> Result<String> {
    let name = args
        .get("name")
        .and_then(|v| v.as_str())
        .context("service_ctl requiere 'name'")?;
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("status");
    let scope = args.get("scope").and_then(|v| v.as_str()).unwrap_or("user");
    let lines = args.get("lines").and_then(|v| v.as_u64()).unwrap_or(40) as usize;

    let scope_flag = if scope == "user" { "--user" } else { "" };
    let mut base: Vec<&str> = Vec::new();
    if !scope_flag.is_empty() {
        base.push(scope_flag);
    }

    match action {
        "status" => {
            let mut a = base.clone();
            a.extend(["status", name, "--no-pager", "-l"]);
            let mut out = run("systemctl", &a).await;

            // Verificar que el binario en ejecución es el del disco.
            let mut p = base.clone();
            p.extend(["show", name, "-p", "MainPID", "--value"]);
            let pid = run("systemctl", &p).await.trim().to_string();
            if !pid.is_empty() && pid != "0" {
                let exe_link = format!("/proc/{pid}/exe");
                if let Ok(target) = std::fs::read_link(&exe_link) {
                    let t = target.to_string_lossy();
                    if t.contains("(deleted)") {
                        out.push_str(&format!(
                            "\n\n⚠ El binario en ejecución está BORRADO del disco (PID {pid}): {t}\n\
                             El servicio corre una versión vieja. Reinícialo para aplicar el deploy."
                        ));
                    } else {
                        out.push_str(&format!("\n\nBinario en ejecución (PID {pid}): {t}"));
                    }
                }
            }
            Ok(out)
        }
        "logs" => {
            let n = lines.to_string();
            let mut a = base.clone();
            a.extend(["-n", n.as_str(), "--no-pager", "-u", name]);
            Ok(run("journalctl", &a).await)
        }
        "restart" | "start" | "stop" => {
            let mut a = base.clone();
            a.extend([action, name]);
            let out = run_detached("systemctl", &a).await;
            // Verificar que quedó activo.
            let mut s = base.clone();
            s.extend(["is-active", name]);
            let state = run("systemctl", &s).await;
            Ok(format!("{out}\nEstado tras {action}: {state}"))
        }
        other => bail!("acción desconocida: {other}"),
    }
}

async fn port_scan(args: &Value) -> Result<String> {
    let port = args.get("port").and_then(|v| v.as_u64());
    let proto = args.get("protocol").and_then(|v| v.as_str()).unwrap_or("all");

    let mut out = String::new();
    if proto == "tcp" || proto == "all" {
        out.push_str("## TCP\n");
        out.push_str(&run("ss", &["-tlnp"]).await);
        out.push('\n');
    }
    if proto == "udp" || proto == "all" {
        out.push_str("\n## UDP\n");
        out.push_str(&run("ss", &["-ulnp"]).await);
        out.push('\n');
    }

    if let Some(p) = port {
        let needle = format!(":{p} ");
        let filtered: Vec<&str> = out
            .lines()
            .filter(|l| l.contains(&needle) || l.contains(&format!(":{p}\t")))
            .collect();
        if filtered.is_empty() {
            return Ok(format!("Nada escuchando en el puerto {p}."));
        }
        return Ok(filtered.join("\n"));
    }
    Ok(out.trim_end().to_string())
}

fn file_outline(args: &Value, cwd: &Path) -> Result<String> {
    let raw = args
        .get("path")
        .and_then(|v| v.as_str())
        .context("file_outline requiere 'path'")?;
    let path = crate::native::resolve_path(raw, cwd);
    let filter = args
        .get("filter")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());
    let limit = args
        .get("limit")
        .and_then(|v| v.as_u64())
        .unwrap_or(150)
        .max(1) as usize;

    // Camino barato: si el fichero ya está en el grafo, se listan sus símbolos
    // desde SQLite sin abrir ni re-extraer el fichero. El extractor solo se usa
    // cuando el fichero no está indexado (repo sin indexar, lenguaje sin
    // extractor o fichero fuera de cualquier proyecto).
    if let Some(out) = outline_from_graph(&path, filter.as_deref(), limit) {
        return Ok(out);
    }

    let content = crate::native::read_text_bounded(&path, MAX_OUTLINE_FILE_BYTES)
        .with_context(|| format!("no se pudo leer {}", path.display()))?;

    let (symbols, relations) = crate::codebase_extract::extract(&path, raw, &content);

    let mut out = format!(
        "{} — {} líneas\n\n",
        path.display(),
        content.lines().count()
    );

    let imports: Vec<&crate::codebase_engine::Relation> = relations
        .iter()
        .filter(|r| r.kind == "IMPORTS")
        .collect();
    if !imports.is_empty() && filter.is_none() {
        out.push_str("Imports:\n");
        for r in imports.iter().take(25) {
            out.push_str(&format!("  {}\n", r.target_qn));
        }
        if imports.len() > 25 {
            out.push_str(&format!("  … (+{} más)\n", imports.len() - 25));
        }
        out.push('\n');
    }

    let mut top: Vec<&crate::codebase_engine::Symbol> = symbols
        .iter()
        .filter(|s| s.label != "File")
        .filter(|s| {
            filter.as_ref().is_none_or(|f| {
                s.name.to_ascii_lowercase().contains(f)
                    || s.signature.to_ascii_lowercase().contains(f)
            })
        })
        .collect();
    top.sort_by_key(|s| s.start_line);

    if top.is_empty() {
        out.push_str("(sin símbolos reconocidos)\n");
    } else {
        out.push_str("Símbolos:\n");
        for s in top.iter().take(limit) {
            out.push_str(&format!(
                "  {:>5}-{:<5}  {:<10} {}\n",
                s.start_line, s.end_line, s.label, s.name
            ));
        }
        if top.len() > limit {
            out.push_str(&format!(
                "  … (+{} más; pasa `filter` o sube `limit`)\n",
                top.len() - limit
            ));
        }
    }
    Ok(out)
}

/// Outline servido desde el grafo nativo, sin tocar el fichero.
///
/// Devuelve `None` si el fichero no está en ningún proyecto indexado, para que
/// el llamador caiga al extractor sobre el contenido real.
fn outline_from_graph(path: &Path, filter: Option<&str>, limit: usize) -> Option<String> {
    let cb = crate::codebase_tools::CodebaseTools::open_default().ok()?;
    let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    if !cb.is_indexed_file(&canon) {
        return None;
    }
    let args = serde_json::json!({
        "path": canon.display().to_string(),
        "filter": filter,
        "limit": limit,
    });
    let out = cb
        .call_blocking("file_symbols", &args, path.parent().unwrap_or(Path::new("/")))
        .ok()?;
    if out.contains("sin símbolos en el grafo") {
        return None;
    }
    Some(format!("[grafo] {out}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn definitions_cover_all_names() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|(n, _, _)| *n).collect();
        for expected in SYSTEM_TOOLS {
            assert!(names.contains(expected), "falta {expected}");
        }
        assert_eq!(defs.len(), SYSTEM_TOOLS.len());
    }

    #[test]
    fn is_system_tool_matches() {
        assert!(is_system_tool("sys_probe"));
        assert!(is_system_tool("service_ctl"));
        assert!(!is_system_tool("bash"));
    }

    #[tokio::test]
    async fn file_outline_supports_dart_ranges_and_filter() {
        let dir = std::env::temp_dir().join(format!("kaede-outline-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let dart = dir.join("episode_page.dart");
        std::fs::write(
            &dart,
            "import '../services/app_player.dart';\n\nclass EpisodePage {\n  void _toggleControls() {}\n  Future<void> play() async {}\n}\n",
        )
        .unwrap();

        let out = call(
            "file_outline",
            &json!({"path": dart.display().to_string(), "filter": "toggle"}),
            &dir,
        )
        .await
        .unwrap();
        assert!(out.contains("4-4"), "should print start-end range: {out}");
        assert!(out.contains("_toggleControls"), "{out}");
        assert!(!out.contains("play"), "filter should hide unmatched symbols: {out}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn sys_probe_returns_sections() {
        let out = call("sys_probe", &json!({"sections": ["disk", "memory"]}), Path::new("/"))
            .await
            .unwrap();
        assert!(out.contains("## Discos"), "{out}");
        assert!(out.contains("## Memoria"), "{out}");
        // No debe incluir secciones no pedidas.
        assert!(!out.contains("## GPU"), "{out}");
    }

    #[tokio::test]
    async fn port_scan_reports_something() {
        let out = call("port_scan", &json!({}), Path::new("/")).await.unwrap();
        assert!(out.contains("TCP"), "{out}");
    }

    #[tokio::test]
    async fn file_outline_lists_symbols_without_full_body() {
        let dir = std::env::temp_dir().join(format!("kaede-outline-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.rs");
        std::fs::write(
            &f,
            "use std::path::Path;\n\npub fn alpha() {\n    let x = 1;\n}\n\npub struct Beta;\n",
        )
        .unwrap();

        let out = call("file_outline", &json!({"path": "a.rs"}), &dir).await.unwrap();
        assert!(out.contains("alpha"), "{out}");
        assert!(out.contains("Beta"), "{out}");
        assert!(out.contains("Imports"), "{out}");
        // No debe volcar el cuerpo entero.
        assert!(!out.contains("let x = 1"), "no debe incluir el cuerpo: {out}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn service_ctl_status_works_on_known_service() {
        // kaede-agentd corre como servicio user en este equipo.
        let out = call(
            "service_ctl",
            &json!({"name": "kaede-agentd", "action": "status"}),
            Path::new("/"),
        )
        .await
        .unwrap();
        assert!(out.contains("kaede-agentd"), "{out}");
    }
}
