use anyhow::{Context, bail};
use chrono::{DateTime, Datelike, Local, TimeZone, Timelike, Utc};
use ignore::WalkBuilder;
use kaede_core::protocol::BackgroundTaskInfo;
use kaede_llm::CancelSignal;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{Mutex, mpsc};
use tokio::task::JoinHandle;
use uuid::Uuid;

/// Notification emitted when a background shell task terminates.
#[derive(Debug, Clone)]
pub struct JobFinishedEvent {
    pub job_id: String,
    pub session_id: Option<String>,
    pub command: String,
    pub cwd: String,
    pub exit_code: i32,
    pub output_tail: String,
}

struct JobEntry {
    session_id: Option<String>,
    command: String,
    cwd: String,
    started_at: DateTime<Utc>,
    output: Arc<Mutex<String>>,
    exit_code: Arc<Mutex<Option<i32>>>,
    stdin: Option<ChildStdin>,
    child: Option<Child>,
    /// PID del proceso bash. Se persiste para poder re-adoptarlo tras un
    /// reinicio del daemon (el Child de tokio no sobrevive al proceso padre).
    pid: Option<u32>,
    /// Fichero donde se vuelca la salida. A diferencia de un pipe, sobrevive
    /// al reinicio del daemon: el hijo sigue escribiendo aunque el padre muera.
    log_path: Option<PathBuf>,
    /// Fichero JSON con los metadatos del job, para re-adoptarlo al arrancar.
    persist_path: Option<PathBuf>,
}

/// Manages background shell processes with stdin interaction and exit notifications.
#[derive(Clone, Default)]
pub struct JobManager {
    jobs: Arc<Mutex<HashMap<String, JobEntry>>>,
    watcher_running: Arc<AtomicBool>,
    exit_tx: Arc<std::sync::Mutex<Option<mpsc::UnboundedSender<JobFinishedEvent>>>>,
    /// Directorio donde se persisten los jobs (log + metadatos). Vacio = sin
    /// persistencia (tests y subagentes efimeros).
    jobs_dir: Arc<std::sync::Mutex<Option<PathBuf>>>,
}

impl JobManager {
    pub fn set_exit_notifier(&self, tx: mpsc::UnboundedSender<JobFinishedEvent>) {
        *self.exit_tx.lock().unwrap() = Some(tx);
    }

    /// Activa la persistencia en disco. Los jobs lanzados a partir de aqui
    /// escriben su salida a un fichero y guardan metadatos para poder
    /// re-adoptarlos si el daemon se reinicia.
    pub fn set_jobs_dir(&self, dir: PathBuf) {
        let _ = std::fs::create_dir_all(&dir);
        *self.jobs_dir.lock().unwrap() = Some(dir);
    }

    fn jobs_dir(&self) -> Option<PathBuf> {
        self.jobs_dir.lock().unwrap().clone()
    }

    pub async fn spawn(&self, command: &str, cwd: &Path) -> anyhow::Result<String> {
        self.spawn_for_session(command, cwd, None).await
    }

    pub async fn spawn_for_session(
        &self,
        command: &str,
        cwd: &Path,
        session_id: Option<&str>,
    ) -> anyhow::Result<String> {
        let job_id = Uuid::new_v4().to_string()[..8].to_string();

        // Con persistencia activa, la salida va a un fichero en vez de a un
        // pipe. Un pipe muere con el proceso padre: si el daemon se reinicia,
        // el hijo recibe SIGPIPE y se pierde la salida. Un fichero sobrevive.
        let (log_path, persist_path) = match self.jobs_dir() {
            Some(dir) => {
                let log = dir.join(format!("{job_id}.log"));
                let meta = dir.join(format!("{job_id}.json"));
                (Some(log), Some(meta))
            }
            None => (None, None),
        };

        // El job debe sobrevivir a un reinicio del daemon. `setsid` NO basta:
        // systemd usa KillMode=control-group y mata todo el cgroup del
        // servicio, incluidos los procesos con sesion propia. La unica forma
        // de sacarlo es lanzarlo en su PROPIO cgroup con `systemd-run --scope`,
        // que lo registra como unidad transitoria independiente.
        //
        // Si systemd-run no esta disponible (contenedor, CI), se cae a setsid,
        // que al menos evita que el job muera por SIGHUP del terminal.
        let mut cmd = if std::path::Path::new("/usr/bin/systemd-run").exists() {
            let mut c = Command::new("/usr/bin/systemd-run");
            c.arg("--user")
                .arg("--scope")
                .arg("--quiet")
                .arg("--collect")
                .arg("--")
                .arg("bash")
                .arg("-lc")
                .arg(command);
            c
        } else {
            let mut c = Command::new("setsid");
            c.arg("bash").arg("-lc").arg(command);
            c
        };
        cmd.current_dir(cwd).stdin(Stdio::piped());

        let out = Arc::new(Mutex::new(String::new()));
        let mut child = if let Some(ref log) = log_path {
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(log)
                .context("no se pudo abrir el log del job")?;
            let file_err = file.try_clone().context("no se pudo clonar el log")?;
            cmd.stdout(Stdio::from(file))
                .stderr(Stdio::from(file_err))
                .spawn()
                .context("failed to spawn background command")?
        } else {
            cmd.stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .context("failed to spawn background command")?
        };

        // Sin fichero, se leen los pipes como antes.
        if log_path.is_none() {
            let _ = attach_child_output_readers(&mut child, Arc::clone(&out));
        }

        let pid = child.id();
        self.adopt_running_child_with(
            child,
            out,
            command,
            cwd,
            session_id,
            Some(job_id),
            pid,
            log_path,
            persist_path,
        )
        .await
    }

    /// Register an already-running child process into the background job registry without killing it.
    pub async fn adopt_running_child(
        &self,
        child: Child,
        output: Arc<Mutex<String>>,
        command: &str,
        cwd: &Path,
        session_id: Option<&str>,
    ) -> anyhow::Result<String> {
        let pid = child.id();
        self.adopt_running_child_with(
            child, output, command, cwd, session_id, None, pid, None, None,
        )
        .await
    }

    /// Variante completa de adopcion, con job_id y rutas de persistencia.
    #[allow(clippy::too_many_arguments)]
    async fn adopt_running_child_with(
        &self,
        mut child: Child,
        output: Arc<Mutex<String>>,
        command: &str,
        cwd: &Path,
        session_id: Option<&str>,
        job_id: Option<String>,
        pid: Option<u32>,
        log_path: Option<PathBuf>,
        persist_path: Option<PathBuf>,
    ) -> anyhow::Result<String> {
        let stdin = child.stdin.take();
        let code = Arc::new(Mutex::new(None));
        let job_id = job_id.unwrap_or_else(|| Uuid::new_v4().to_string()[..8].to_string());
        let started_at = Utc::now();

        self.jobs.lock().await.insert(
            job_id.clone(),
            JobEntry {
                session_id: session_id.map(str::to_string),
                command: command.to_string(),
                cwd: cwd.display().to_string(),
                started_at,
                output,
                exit_code: code,
                stdin,
                child: Some(child),
                pid,
                log_path: log_path.clone(),
                persist_path: persist_path.clone(),
            },
        );

        // Metadatos en disco para poder re-adoptar tras un reinicio.
        if let Some(ref meta) = persist_path {
            let record = json!({
                "job_id": job_id,
                "pid": pid,
                "session_id": session_id,
                "command": command,
                "cwd": cwd.display().to_string(),
                "started_at": started_at.to_rfc3339(),
                "log_path": log_path.as_ref().map(|p| p.display().to_string()),
            });
            let _ = std::fs::write(meta, serde_json::to_string_pretty(&record).unwrap_or_default());
        }

        self.ensure_watcher();
        Ok(job_id)
    }

    /// Re-adopta los jobs que sobrevivieron a un reinicio del daemon.
    ///
    /// Lee los metadatos persistidos, comprueba con `kill(pid, 0)` si el
    /// proceso sigue vivo y, si es asi, lo registra de nuevo leyendo su salida
    /// del fichero de log. Los que ya terminaron se marcan con su exit code
    /// desconocido y se dejan consultables.
    pub async fn restore_persisted(&self) -> usize {
        let Some(dir) = self.jobs_dir() else {
            return 0;
        };
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return 0;
        };

        let mut restored = 0usize;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Ok(rec) = serde_json::from_str::<serde_json::Value>(&raw) else {
                continue;
            };
            let Some(job_id) = rec.get("job_id").and_then(|v| v.as_str()) else {
                continue;
            };
            let pid = rec.get("pid").and_then(|v| v.as_u64()).map(|p| p as u32);
            let command = rec.get("command").and_then(|v| v.as_str()).unwrap_or("");
            let cwd = rec.get("cwd").and_then(|v| v.as_str()).unwrap_or("/");
            let session_id = rec.get("session_id").and_then(|v| v.as_str());
            let log_path = rec
                .get("log_path")
                .and_then(|v| v.as_str())
                .map(PathBuf::from);
            let started_at = rec
                .get("started_at")
                .and_then(|v| v.as_str())
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|d| d.with_timezone(&Utc))
                .unwrap_or_else(Utc::now);

            let alive = pid.map(process_alive).unwrap_or(false);

            // Cargar la salida ya escrita en el log.
            let existing = log_path
                .as_ref()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .unwrap_or_default();
            let out = Arc::new(Mutex::new(existing));
            let code = Arc::new(Mutex::new(if alive { None } else { Some(-1) }));

            self.jobs.lock().await.insert(
                job_id.to_string(),
                JobEntry {
                    session_id: session_id.map(str::to_string),
                    command: command.to_string(),
                    cwd: cwd.to_string(),
                    started_at,
                    output: out,
                    exit_code: code,
                    stdin: None,
                    // Sin Child: el proceso no es hijo nuestro tras el reinicio.
                    // Se vigila por PID en poll_finished.
                    child: None,
                    pid,
                    log_path,
                    persist_path: Some(path.clone()),
                },
            );
            restored += 1;
            tracing::info!(
                job_id = %job_id,
                pid = ?pid,
                alive,
                "job re-adoptado tras reinicio"
            );
        }

        if restored > 0 {
            self.ensure_watcher();
        }
        restored
    }

    fn ensure_watcher(&self) {
        if self
            .watcher_running
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        let mgr = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(350)).await;
                let (finished, has_running) = mgr.poll_finished().await;
                if let Some(tx) = mgr.exit_tx.lock().unwrap().clone() {
                    for ev in finished {
                        let _ = tx.send(ev);
                    }
                }
                if !has_running {
                    mgr.watcher_running.store(false, Ordering::SeqCst);
                    break;
                }
            }
        });
    }

    async fn poll_finished(&self) -> (Vec<JobFinishedEvent>, bool) {
        let mut jobs = self.jobs.lock().await;
        let mut finished = Vec::new();
        let mut any_running = false;

        for (id, entry) in jobs.iter_mut() {
            // Job con Child vivo (lanzado en este proceso).
            if let Some(ref mut ch) = entry.child {
                match ch.try_wait() {
                    Ok(Some(status)) => {
                        let c = status.code().unwrap_or(-1);
                        *entry.exit_code.lock().await = Some(c);
                        entry.child = None;
                        entry.stdin = None;
                        let out = entry.output.lock().await.clone();
                        finished.push(JobFinishedEvent {
                            job_id: id.clone(),
                            session_id: entry.session_id.clone(),
                            command: entry.command.clone(),
                            cwd: entry.cwd.clone(),
                            exit_code: c,
                            output_tail: tail_chars(&out, 2000),
                        });
                        cleanup_job_files(entry);
                    }
                    Ok(None) => {
                        any_running = true;
                    }
                    Err(_) => {
                        entry.child = None;
                        entry.stdin = None;
                    }
                }
                continue;
            }

            // Job re-adoptado tras un reinicio: no hay Child, se vigila el PID.
            if let Some(pid) = entry.pid {
                let already_done = entry.exit_code.lock().await.is_some();
                if already_done {
                    continue;
                }
                if process_alive(pid) {
                    any_running = true;
                    // Refrescar la salida desde el fichero de log.
                    if let Some(ref log) = entry.log_path
                        && let Ok(text) = std::fs::read_to_string(log)
                    {
                        let mut guard = entry.output.lock().await;
                        *guard = text;
                    }
                } else {
                    // El proceso termino mientras no estabamos: recoger salida
                    // final y marcar exit code desconocido (-1).
                    if let Some(ref log) = entry.log_path
                        && let Ok(text) = std::fs::read_to_string(log)
                    {
                        let mut guard = entry.output.lock().await;
                        *guard = text;
                    }
                    *entry.exit_code.lock().await = Some(-1);
                    let out = entry.output.lock().await.clone();
                    finished.push(JobFinishedEvent {
                        job_id: id.clone(),
                        session_id: entry.session_id.clone(),
                        command: entry.command.clone(),
                        cwd: entry.cwd.clone(),
                        exit_code: -1,
                        output_tail: tail_chars(&out, 2000),
                    });
                    cleanup_job_files(entry);
                }
            }
        }
        (finished, any_running)
    }

    pub async fn status(&self, job_id: &str) -> anyhow::Result<String> {
        let mut jobs = self.jobs.lock().await;
        let entry = jobs
            .get_mut(job_id)
            .with_context(|| format!("unknown job_id '{job_id}'"))?;
        if let Some(ref mut ch) = entry.child
            && let Ok(Some(status)) = ch.try_wait()
        {
            *entry.exit_code.lock().await = Some(status.code().unwrap_or(-1));
            entry.child = None;
            entry.stdin = None;
        }
        let code = *entry.exit_code.lock().await;
        let out = entry.output.lock().await.clone();
        let tail = tail_chars(&out, 4000);
        let elapsed_secs = (Utc::now() - entry.started_at).num_seconds().max(0) as u64;
        Ok(json!({
            "job_id": job_id,
            "running": code.is_none(),
            "exit_code": code,
            "elapsed_secs": elapsed_secs,
            "cwd": entry.cwd,
            "command": entry.command,
            "output_tail": tail
        })
        .to_string())
    }

    pub async fn send_input(&self, job_id: &str, input: &str) -> anyhow::Result<String> {
        let mut jobs = self.jobs.lock().await;
        let entry = jobs
            .get_mut(job_id)
            .with_context(|| format!("unknown job_id '{job_id}'"))?;
        let stdin = entry
            .stdin
            .as_mut()
            .context("background job stdin is closed or job has exited")?;
        stdin
            .write_all(input.as_bytes())
            .await
            .context("failed to write stdin to background job")?;
        stdin.flush().await.ok();
        Ok(format!("Delivered {} bytes to job {job_id} stdin", input.len()))
    }

    pub async fn list(&self) -> String {
        let items: Vec<Value> = self
            .list_infos(None)
            .await
            .into_iter()
            .map(|info| {
                json!({
                    "job_id": info.id,
                    "running": info.running,
                    "exit_code": info.exit_code,
                    "elapsed_secs": info.elapsed_secs,
                    "command": info.command
                })
            })
            .collect();
        Value::Array(items).to_string()
    }

    pub async fn list_infos(&self, session_filter: Option<&str>) -> Vec<BackgroundTaskInfo> {
        let mut jobs = self.jobs.lock().await;
        let mut items = Vec::new();
        for (id, entry) in jobs.iter_mut() {
            if let Some(ref mut ch) = entry.child
                && let Ok(Some(status)) = ch.try_wait()
            {
                *entry.exit_code.lock().await = Some(status.code().unwrap_or(-1));
                entry.child = None;
                entry.stdin = None;
            }
            if let Some(filter) = session_filter
                && entry.session_id.as_deref() != Some(filter)
            {
                continue;
            }
            let code = *entry.exit_code.lock().await;
            let elapsed_secs = (Utc::now() - entry.started_at).num_seconds().max(0) as u64;
            items.push(BackgroundTaskInfo {
                id: id.clone(),
                session_id: entry.session_id.clone(),
                command: entry.command.clone(),
                cwd: entry.cwd.clone(),
                running: code.is_none(),
                exit_code: code,
                started_at: entry.started_at.to_rfc3339(),
                elapsed_secs,
            });
        }
        items.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        items
    }

    pub async fn kill(&self, job_id: &str) -> anyhow::Result<String> {
        let mut jobs = self.jobs.lock().await;
        let entry = jobs
            .get_mut(job_id)
            .with_context(|| format!("unknown job_id '{job_id}'"))?;

        // Job lanzado en este proceso: se mata por Child.
        if let Some(ref mut ch) = entry.child {
            ch.kill().await?;
            *entry.exit_code.lock().await = Some(-9);
            entry.child = None;
            entry.stdin = None;
            cleanup_job_files(entry);
            return Ok(format!("Killed background job {job_id}"));
        }

        // Job re-adoptado tras un reinicio: no hay Child, se mata por PID.
        // El proceso vive en su propio cgroup (systemd-run --scope), asi que
        // se usa `systemctl --user stop` sobre la unidad si existe, y si no
        // se envia SIGTERM al grupo de procesos.
        if let Some(pid) = entry.pid
            && process_alive(pid)
        {
            let killed = kill_process_tree(pid);
            *entry.exit_code.lock().await = Some(-9);
            cleanup_job_files(entry);
            if killed {
                return Ok(format!("Killed background job {job_id} (pid {pid})"));
            }
            anyhow::bail!("no se pudo matar el job {job_id} (pid {pid})");
        }

        Ok(format!("Background job {job_id} already finished"))
    }
}

fn attach_child_output_readers(
    child: &mut Child,
    out: Arc<Mutex<String>>,
) -> (Option<JoinHandle<()>>, Option<JoinHandle<()>>) {
    let stdout_task = child
        .stdout
        .take()
        .map(|stdout| spawn_pipe_reader(stdout, Arc::clone(&out)));
    let stderr_task = child
        .stderr
        .take()
        .map(|stderr| spawn_pipe_reader(stderr, out));
    (stdout_task, stderr_task)
}

fn spawn_pipe_reader<R: AsyncRead + Unpin + Send + 'static>(
    mut reader: R,
    out: Arc<Mutex<String>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut buf = [0u8; 4096];
        while let Ok(n) = reader.read(&mut buf).await {
            if n == 0 {
                break;
            }
            let text = sanitize_tool_output(&buf[..n]);
            if text.is_empty() {
                continue;
            }
            let mut guard = out.lock().await;
            if guard.len() < MAX_TOOL_OUTPUT_BYTES {
                guard.push_str(&text);
            }
        }
    })
}

/// Tope duro de salida cruda que se acumula por comando. Se recorta despues al
/// presupuesto del modelo en `format_completed_output`.
const MAX_TOOL_OUTPUT_BYTES: usize = 256_000;

/// Presupuesto de caracteres que ve el modelo. Por encima de esto el resultado
/// se recorta por el medio (cabeza + cola) en vez de volcar megabytes al contexto.
const MODEL_OUTPUT_BUDGET_CHARS: usize = 24_000;

/// Convierte bytes crudos de un pipe en texto apto para el contexto del modelo.
///
/// Un `cat` de un binario (ELF, imagen, .deb) metia 259 KB de basura en el
/// historial y desestabilizaba el turno. Aqui se corta en el primer NUL, se
/// descartan los caracteres de control y se eliminan las secuencias ANSI.
pub fn sanitize_tool_output(raw: &[u8]) -> String {
    // Un NUL es la senal mas fiable de contenido binario: cortar ahi.
    let slice = match raw.iter().position(|b| *b == 0) {
        Some(idx) => &raw[..idx],
        None => raw,
    };
    let text = String::from_utf8_lossy(slice);
    strip_ansi_and_control(&text)
}

fn strip_ansi_and_control(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\u{1b}' => {
                // CSI: ESC [ ... letra final. OSC: ESC ] ... BEL/ST.
                match chars.peek() {
                    Some('[') => {
                        chars.next();
                        for n in chars.by_ref() {
                            if ('@'..='~').contains(&n) {
                                break;
                            }
                        }
                    }
                    Some(']') => {
                        chars.next();
                        for n in chars.by_ref() {
                            if n == '\u{7}' || n == '\u{1b}' {
                                break;
                            }
                        }
                    }
                    _ => {
                        chars.next();
                    }
                }
            }
            '\n' | '\t' => out.push(c),
            c if (c as u32) < 0x20 || c == '\u{7f}' => {}
            c => out.push(c),
        }
    }
    out
}

/// Recorta la salida al presupuesto del modelo conservando cabeza y cola.
/// La cola importa porque los errores suelen salir al final.
pub fn clip_for_model(text: &str) -> String {
    let total = text.chars().count();
    if total <= MODEL_OUTPUT_BUDGET_CHARS {
        return text.to_string();
    }
    let head_budget = MODEL_OUTPUT_BUDGET_CHARS * 2 / 5;
    let tail_budget = MODEL_OUTPUT_BUDGET_CHARS - head_budget;
    let head: String = text.chars().take(head_budget).collect();
    let tail: String = text
        .chars()
        .skip(total - tail_budget)
        .collect::<String>();
    format!(
        "{head}\n\n[... {omitted} caracteres omitidos de {total} totales. Acota la salida (head/tail/grep/wc) para ver el resto ...]\n\n{tail}",
        omitted = total - head_budget - tail_budget
    )
}

/// Mata un proceso y sus hijos.
///
/// Primero intenta `systemctl --user stop` sobre la unidad transitoria del
/// scope (los jobs se lanzan con `systemd-run --scope`, asi que systemd sabe
/// cual es). Si no hay unidad, envia SIGTERM al grupo y luego SIGKILL.
fn kill_process_tree(pid: u32) -> bool {
    // Intentar por unidad de systemd: el scope se llama run-p<pid>-i<inv>.scope
    if let Ok(entries) = std::fs::read_dir("/proc") {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let Ok(cgroup) = std::fs::read_to_string(format!("/proc/{name}/cgroup")) else {
                continue;
            };
            if cgroup.contains(&format!("run-p{pid}-")) {
                if let Some(unit) = cgroup
                    .split('/')
                    .next_back()
                    .map(|s| s.trim().to_string())
                    .filter(|s| s.ends_with(".scope"))
                {
                    let _ = std::process::Command::new("systemctl")
                        .args(["--user", "stop", &unit])
                        .output();
                    return true;
                }
            }
        }
    }

    // Fallback: SIGTERM al grupo, luego SIGKILL.
    let _ = std::process::Command::new("kill")
        .args(["-TERM", &format!("-{pid}")])
        .output();
    std::thread::sleep(std::time::Duration::from_millis(300));
    if process_alive(pid) {
        let _ = std::process::Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .output();
    }
    !process_alive(pid)
}

/// True si el proceso con ese PID sigue vivo.
///
/// Se usa `kill(pid, 0)`, que no envia ninguna senal: solo comprueba
/// permisos y existencia. Es la forma portable de sondear sin libc.
fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // /proc/<pid> existe solo mientras el proceso vive (o es zombie).
    let proc_dir = format!("/proc/{pid}");
    if !std::path::Path::new(&proc_dir).exists() {
        return false;
    }
    // Descartar zombies: el estado esta en /proc/<pid>/stat, campo 3.
    if let Ok(stat) = std::fs::read_to_string(format!("{proc_dir}/stat"))
        && let Some(rest) = stat.rsplit_once(')')
    {
        let state = rest.1.trim().chars().next().unwrap_or(' ');
        return state != 'Z';
    }
    true
}

/// Borra los ficheros de persistencia de un job terminado.
///
/// El log se conserva un rato por si el agente quiere releerlo; los metadatos
/// se borran para que no se re-adopte un job ya cerrado en el proximo arranque.
fn cleanup_job_files(entry: &JobEntry) {
    if let Some(ref meta) = entry.persist_path {
        let _ = std::fs::remove_file(meta);
    }
}

fn tail_chars(text: &str, max_chars: usize) -> String {
    text.chars()
        .rev()
        .take(max_chars)
        .collect::<String>()
        .chars()
        .rev()
        .collect()
}

pub fn resolve_path(raw: &str, cwd: &Path) -> PathBuf {
    let expanded = if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = dirs_home() {
            home.join(rest)
        } else {
            PathBuf::from(raw)
        }
    } else {
        PathBuf::from(raw)
    };
    if expanded.is_absolute() {
        expanded
    } else {
        cwd.join(expanded)
    }
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

pub fn read_file_lines(
    path: &Path,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> anyhow::Result<String> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let lines: Vec<&str> = raw.lines().collect();
    if lines.is_empty() {
        return Ok(format!("{} is empty (0 lines)", path.display()));
    }
    let start = start_line.unwrap_or(1).max(1);
    let end = end_line.unwrap_or_else(|| (start + 399).min(lines.len())).min(lines.len());
    if start > lines.len() {
        bail!("start_line {start} exceeds file length ({} lines)", lines.len());
    }
    let mut out = Vec::with_capacity(end - start + 2);
    out.push(format!(
        "Showing lines {start}-{end} of {} ({})",
        lines.len(),
        path.display()
    ));
    for idx in start..=end {
        out.push(format!("{idx}: {}", lines[idx - 1]));
    }
    Ok(out.join("\n"))
}

/// Atomic edit operation for `edit_file`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditOp {
    pub target: String,
    pub replacement: String,
    #[serde(default)]
    pub replace_all: bool,
}

#[derive(Debug, Clone)]
pub struct EditResult {
    pub summary: String,
    pub diff: String,
}

pub fn write_file_content(path: &Path, content: &str, append: bool) -> anyhow::Result<String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if append {
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        f.write_all(content.as_bytes())?;
        Ok(format!("Appended {} bytes to {}", content.len(), path.display()))
    } else {
        fs::write(path, content)?;
        Ok(format!("Wrote {} bytes to {}", content.len(), path.display()))
    }
}

pub fn edit_file_exact(
    path: &Path,
    target: &str,
    replacement: &str,
    replace_all: bool,
) -> anyhow::Result<EditResult> {
    edit_file_multi(
        path,
        &[EditOp {
            target: target.to_string(),
            replacement: replacement.to_string(),
            replace_all,
        }],
    )
}

/// Apply one or more non-overlapping edits atomically against the current file contents and return a unified diff.
pub fn edit_file_multi(path: &Path, edits: &[EditOp]) -> anyhow::Result<EditResult> {
    if edits.is_empty() {
        bail!("edits list cannot be empty");
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;

    let mut spans: Vec<(usize, usize, &str)> = Vec::new();
    let mut total_replaced = 0usize;

    for (idx, op) in edits.iter().enumerate() {
        if op.target.is_empty() {
            bail!("edit #{idx} has empty target");
        }
        let matches: Vec<(usize, &str)> = raw.match_indices(&op.target).collect();
        if matches.is_empty() {
            bail!("target text #{} not found in {}", idx + 1, path.display());
        }
        if matches.len() > 1 && !op.replace_all {
            bail!(
                "target #{} matched {} times in {}; provide more context or set replace_all=true",
                idx + 1,
                matches.len(),
                path.display()
            );
        }
        for (start, m) in matches {
            spans.push((start, start + m.len(), op.replacement.as_str()));
            total_replaced += 1;
        }
    }

    spans.sort_by_key(|(s, e, _)| (*s, *e));
    for w in spans.windows(2) {
        if w[0].1 > w[1].0 {
            bail!(
                "overlapping edit targets detected near byte {} in {}",
                w[1].0,
                path.display()
            );
        }
    }

    let mut updated = String::with_capacity(raw.len());
    let mut cursor = 0usize;
    for (start, end, repl) in spans {
        updated.push_str(&raw[cursor..start]);
        updated.push_str(repl);
        cursor = end;
    }
    updated.push_str(&raw[cursor..]);

    fs::write(path, &updated)?;
    let diff = generate_unified_diff(&raw, &updated, &path.display().to_string());
    Ok(EditResult {
        summary: format!(
            "Edited {} ({total_replaced} replacement(s) across {} edit(s))",
            path.display(),
            edits.len()
        ),
        diff,
    })
}

/// Generate a compact unified diff for display in TUI and tool results.
pub fn generate_unified_diff(before: &str, after: &str, label: &str) -> String {
    if before == after {
        return String::new();
    }
    let a: Vec<&str> = before.lines().collect();
    let b: Vec<&str> = after.lines().collect();

    // Trim common prefix and suffix to keep LCS fast and focused.
    let mut prefix = 0usize;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut a_end = a.len();
    let mut b_end = b.len();
    while a_end > prefix && b_end > prefix && a[a_end - 1] == b[b_end - 1] {
        a_end -= 1;
        b_end -= 1;
    }

    #[derive(Clone, Copy)]
    enum Op<'a> {
        Eq(usize, &'a str),
        Del(&'a str),
        Add(&'a str),
    }

    let mut ops: Vec<Op<'_>> = Vec::new();
    for (idx, line) in a[..prefix].iter().enumerate() {
        ops.push(Op::Eq(idx + 1, line));
    }

    let mid_a = &a[prefix..a_end];
    let mid_b = &b[prefix..b_end];
    if mid_a.len() * mid_b.len() <= 250_000 {
        let m = mid_a.len();
        let n = mid_b.len();
        let mut dp = vec![vec![0u32; n + 1]; m + 1];
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                dp[i][j] = if mid_a[i] == mid_b[j] {
                    dp[i + 1][j + 1] + 1
                } else {
                    dp[i + 1][j].max(dp[i][j + 1])
                };
            }
        }
        let (mut i, mut j) = (0usize, 0usize);
        while i < m && j < n {
            if mid_a[i] == mid_b[j] {
                ops.push(Op::Eq(prefix + i + 1, mid_a[i]));
                i += 1;
                j += 1;
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                ops.push(Op::Del(mid_a[i]));
                i += 1;
            } else {
                ops.push(Op::Add(mid_b[j]));
                j += 1;
            }
        }
        while i < m {
            ops.push(Op::Del(mid_a[i]));
            i += 1;
        }
        while j < n {
            ops.push(Op::Add(mid_b[j]));
            j += 1;
        }
    } else {
        for line in mid_a {
            ops.push(Op::Del(line));
        }
        for line in mid_b {
            ops.push(Op::Add(line));
        }
    }

    for (offset, line) in a[a_end..].iter().enumerate() {
        ops.push(Op::Eq(a_end + offset + 1, line));
    }

    let changed_indices: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(idx, op)| match op {
            Op::Del(_) | Op::Add(_) => Some(idx),
            Op::Eq(_, _) => None,
        })
        .collect();
    if changed_indices.is_empty() {
        return String::new();
    }

    let ctx = 2usize;
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for idx in changed_indices {
        let s = idx.saturating_sub(ctx);
        let e = (idx + ctx + 1).min(ops.len());
        if let Some(last) = ranges.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            ranges.push((s, e));
        }
    }

    let mut out = vec![format!("--- a/{label}"), format!("+++ b/{label}")];
    for (s, e) in ranges {
        let start_line = ops[s..]
            .iter()
            .find_map(|o| match o {
                Op::Eq(l, _) => Some(*l),
                _ => None,
            })
            .unwrap_or(prefix + 1);
        let old_count = ops[s..e]
            .iter()
            .filter(|o| matches!(o, Op::Eq(_, _) | Op::Del(_)))
            .count();
        let new_count = ops[s..e]
            .iter()
            .filter(|o| matches!(o, Op::Eq(_, _) | Op::Add(_)))
            .count();
        out.push(format!("@@ -{start_line},{old_count} +{start_line},{new_count} @@"));
        for op in &ops[s..e] {
            match op {
                Op::Eq(_, l) => out.push(format!(" {l}")),
                Op::Del(l) => out.push(format!("-{l}")),
                Op::Add(l) => out.push(format!("+{l}")),
            }
        }
    }
    out.join("\n")
}

/// Compute the next local epoch matching a standard 5-field cron expression (`m h dom mon dow`).
pub fn next_cron_epoch(expr: &str, after_epoch: i64) -> anyhow::Result<i64> {
    let fields: Vec<&str> = expr.split_whitespace().collect();
    if fields.len() != 5 {
        bail!("cron expression must have 5 fields (min hour dom month dow), got '{}'", expr);
    }
    let mins = parse_cron_field(fields[0], 0, 59)?;
    let hours = parse_cron_field(fields[1], 0, 23)?;
    let doms = parse_cron_field(fields[2], 1, 31)?;
    let months = parse_cron_field(fields[3], 1, 12)?;
    let dows = parse_cron_field(fields[4], 0, 6)?;

    let mut candidate = after_epoch - (after_epoch % 60) + 60;
    let limit = candidate + 366 * 86_400;
    while candidate <= limit {
        if let Some(dt) = Local.timestamp_opt(candidate, 0).single() {
            let m = dt.minute() as u32;
            let h = dt.hour() as u32;
            let dom = dt.day();
            let mon = dt.month();
            let dow = dt.weekday().num_days_from_sunday();
            if mins.contains(&m)
                && hours.contains(&h)
                && doms.contains(&dom)
                && months.contains(&mon)
                && dows.contains(&dow)
            {
                return Ok(candidate);
            }
        }
        candidate += 60;
    }
    bail!("no cron match within 366 days for '{expr}'")
}

fn parse_cron_field(spec: &str, min: u32, max: u32) -> anyhow::Result<Vec<u32>> {
    let mut vals = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        let (range_part, step) = if let Some((r, s)) = part.split_once('/') {
            let st: u32 = s.parse().with_context(|| format!("invalid cron step '{s}'"))?;
            if st == 0 {
                bail!("cron step cannot be 0");
            }
            (r, st)
        } else {
            (part, 1)
        };

        let (start, end) = if range_part == "*" {
            (min, max)
        } else if let Some((a, b)) = range_part.split_once('-') {
            let sa: u32 = a.parse().with_context(|| format!("invalid cron value '{a}'"))?;
            let sb: u32 = b.parse().with_context(|| format!("invalid cron value '{b}'"))?;
            if sa < min || sb > max || sa > sb {
                bail!("cron range '{range_part}' out of bounds {min}-{max}");
            }
            (sa, sb)
        } else {
            let v: u32 = range_part
                .parse()
                .with_context(|| format!("invalid cron value '{range_part}'"))?;
            let normalized = if max == 6 && v == 7 { 0 } else { v };
            if normalized < min || normalized > max {
                bail!("cron value '{normalized}' out of bounds {min}-{max}");
            }
            (normalized, normalized)
        };

        let mut cur = start;
        while cur <= end {
            if !vals.contains(&cur) {
                vals.push(cur);
            }
            cur += step;
        }
    }
    if vals.is_empty() {
        bail!("empty cron field '{spec}'");
    }
    Ok(vals)
}

pub fn find_files_in_dir(root: &Path, pattern: Option<&str>, limit: usize) -> anyhow::Result<String> {
    let matcher = pattern
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Regex::new)
        .transpose()
        .context("invalid regex pattern")?;
    let mut results = Vec::new();
    for entry in WalkBuilder::new(root)
        .hidden(false)
        .filter_entry(|e| e.file_name() != ".git" && e.file_name() != "target" && e.file_name() != "node_modules")
        .build()
        .flatten()
    {
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let path_str = entry.path().display().to_string();
        if matcher.as_ref().is_none_or(|re| re.is_match(&path_str)) {
            results.push(path_str);
            if results.len() >= limit {
                break;
            }
        }
    }
    if results.is_empty() {
        return Ok("No matching files.".to_string());
    }
    Ok(results.join("\n"))
}

pub fn grep_in_dir(
    root: &Path,
    pattern: &str,
    is_regex: bool,
    limit: usize,
) -> anyhow::Result<String> {
    let compiled = if is_regex {
        Regex::new(pattern).context("invalid regex")?
    } else {
        Regex::new(&regex::escape(pattern))?
    };
    let mut hits = Vec::new();
    for entry in WalkBuilder::new(root)
        .hidden(false)
        .filter_entry(|e| e.file_name() != ".git" && e.file_name() != "target" && e.file_name() != "node_modules")
        .build()
        .flatten()
    {
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let Ok(content) = fs::read_to_string(entry.path()) else {
            continue;
        };
        for (idx, line) in content.lines().enumerate() {
            if compiled.is_match(line) {
                let clipped: String = line.chars().take(240).collect();
                hits.push(format!("{}:{}: {}", entry.path().display(), idx + 1, clipped));
                if hits.len() >= limit {
                    return Ok(hits.join("\n"));
                }
            }
        }
    }
    if hits.is_empty() {
        return Ok("No matches found.".to_string());
    }
    Ok(hits.join("\n"))
}

pub async fn run_bash_foreground(
    command: &str,
    cwd: &Path,
    timeout_secs: u64,
) -> anyhow::Result<String> {
    let (out, _) = run_bash_foreground_interruptible(
        command,
        cwd,
        timeout_secs,
        None,
        &JobManager::default(),
        None,
    )
    .await?;
    Ok(out)
}

/// Run a foreground bash command that cleanly yields into `JobManager` if `cancel` triggers mid-execution.
pub async fn run_bash_foreground_interruptible(
    command: &str,
    cwd: &Path,
    timeout_secs: u64,
    cancel: Option<&CancelSignal>,
    jobs: &JobManager,
    session_id: Option<&str>,
) -> anyhow::Result<(String, bool)> {
    let mut cmd = build_foreground_bash_command(command);
    let mut child = cmd
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to execute bash")?;

    let out = Arc::new(Mutex::new(String::new()));
    let (stdout_task, stderr_task) = attach_child_output_readers(&mut child, Arc::clone(&out));
    let timeout = tokio::time::sleep(Duration::from_secs(timeout_secs.max(1)));
    tokio::pin!(timeout);

    if let Some(sig) = cancel {
        tokio::select! {
            biased;
            _ = sig.cancelled() => {
                let job_id = jobs
                    .adopt_running_child(child, Arc::clone(&out), command, cwd, session_id)
                    .await?;
                let partial = tail_chars(&out.lock().await, 4000);
                return Ok((
                    format!(
                        "Foreground command yielded to background job_id={job_id} due to user interruption.\nOutput so far:\n{partial}"
                    ),
                    true,
                ));
            }
            wait_res = child.wait() => {
                let status = wait_res?;
                drain_reader_handles(stdout_task, stderr_task).await;
                let text = format_completed_output(status.code().unwrap_or(-1), &out.lock().await);
                return Ok((text, false));
            }
            _ = &mut timeout => {
                let _ = child.kill().await;
                bail!("command timed out after {timeout_secs}s");
            }
        }
    } else {
        tokio::select! {
            wait_res = child.wait() => {
                let status = wait_res?;
                drain_reader_handles(stdout_task, stderr_task).await;
                let text = format_completed_output(status.code().unwrap_or(-1), &out.lock().await);
                Ok((text, false))
            }
            _ = &mut timeout => {
                let _ = child.kill().await;
                bail!("command timed out after {timeout_secs}s");
            }
        }
    }
}

fn should_detach_systemd_scope(command: &str) -> bool {
    let lower = command.to_lowercase();
    (lower.contains("kaede-agentd") && lower.contains("systemctl"))
        || lower.contains("kaede restart")
}

fn build_foreground_bash_command(command: &str) -> Command {
    if should_detach_systemd_scope(command) && std::path::Path::new("/usr/bin/systemd-run").is_file() {
        let mut cmd = Command::new("/usr/bin/systemd-run");
        cmd.args([
            "--user",
            "--scope",
            "--quiet",
            "--collect",
            "--",
            "bash",
            "-lc",
            command,
        ]);
        cmd
    } else {
        let mut cmd = Command::new("bash");
        cmd.arg("-lc").arg(command);
        cmd
    }
}

async fn drain_reader_handles(stdout: Option<JoinHandle<()>>, stderr: Option<JoinHandle<()>>) {
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        if let Some(h) = stdout {
            let _ = h.await;
        }
        if let Some(h) = stderr {
            let _ = h.await;
        }
    })
    .await;
}

fn format_completed_output(code: i32, combined_stream: &str) -> String {
    let mut combined = format!("exit_code: {code}\n");
    if !combined_stream.trim().is_empty() {
        combined.push_str(&clip_for_model(combined_stream));
    }
    combined
}

/// Fetch web page preferring local `obscura fetch`, falling back cleanly to `reqwest`.
pub async fn web_fetch_url(url: &str, obscura_bin: &str) -> anyhow::Result<String> {
    if !obscura_bin.trim().is_empty() {
        let attempt = tokio::time::timeout(
            Duration::from_secs(35),
            Command::new(obscura_bin)
                .args(["fetch", url])
                .output(),
        )
        .await;
        if let Ok(Ok(output)) = attempt
            && output.status.success()
        {
            let txt = String::from_utf8_lossy(&output.stdout).to_string();
            if !txt.trim().is_empty() {
                return Ok(txt);
            }
        }
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()?;
    let resp = client
        .get(url)
        .header("User-Agent", "kaede-agent/0.1")
        .send()
        .await
        .with_context(|| format!("failed to fetch {url}"))?;
    let status = resp.status();
    let body = resp.text().await?;
    if !status.is_success() {
        bail!("HTTP {status} fetching {url}: {body}");
    }
    Ok(strip_html_tags(&body))
}

fn strip_html_tags(input: &str) -> String {
    static SCRIPT_RE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"(?is)<(script|style)[^>]*>.*?</(script|style)>").unwrap());
    static TAG_RE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"<[^>]+>").unwrap());
    static WS_RE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());

    let no_scripts = SCRIPT_RE.replace_all(input, " ");
    let plain = TAG_RE.replace_all(&no_scripts, "\n");
    let collapsed = WS_RE.replace_all(&plain, "\n\n");
    collapsed.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn background_job_persists_output_to_file_and_survives_restart() {
        let dir = std::env::temp_dir().join(format!("kaede-jobs-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mgr = JobManager::default();
        mgr.set_jobs_dir(dir.clone());

        // Job que escribe y termina rapido.
        let job_id = mgr
            .spawn_for_session("echo persist-test-output", Path::new("/tmp"), Some("s1"))
            .await
            .unwrap();

        // El log debe existir en disco con la salida.
        let log = dir.join(format!("{job_id}.log"));
        assert!(log.exists(), "no se creo el log del job");
        let meta = dir.join(format!("{job_id}.json"));
        assert!(meta.exists(), "no se crearon los metadatos del job");

        // Esperar a que termine y se limpie el JSON.
        for _ in 0..40 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if !meta.exists() {
                break;
            }
        }
        let content = std::fs::read_to_string(&log).unwrap_or_default();
        assert!(
            content.contains("persist-test-output"),
            "el log no tiene la salida: {content:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn restore_persisted_readopts_live_job() {
        let dir = std::env::temp_dir().join(format!("kaede-restore-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // Simular un job que sobrevivio: proceso vivo + metadatos + log.
        let mut child = tokio::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        let job_id = "restore1";
        let log = dir.join(format!("{job_id}.log"));
        std::fs::write(&log, "salida previa\n").unwrap();
        let meta = dir.join(format!("{job_id}.json"));
        std::fs::write(
            &meta,
            serde_json::json!({
                "job_id": job_id,
                "pid": pid,
                "session_id": "s1",
                "command": "sleep 30",
                "cwd": "/tmp",
                "started_at": Utc::now().to_rfc3339(),
                "log_path": log.display().to_string(),
            })
            .to_string(),
        )
        .unwrap();

        let mgr = JobManager::default();
        mgr.set_jobs_dir(dir.clone());
        let restored = mgr.restore_persisted().await;
        assert_eq!(restored, 1, "deberia re-adoptar 1 job");

        // El job debe aparecer como running y con la salida previa cargada.
        let status = mgr.status(job_id).await.unwrap();
        let v: serde_json::Value = serde_json::from_str(&status).unwrap();
        assert_eq!(v["running"], true, "el job vivo debe reportarse running");
        assert!(
            v["output_tail"].as_str().unwrap_or("").contains("salida previa"),
            "no cargo la salida del log: {status}"
        );

        let _ = child.kill().await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn process_alive_detects_self_and_rejects_bogus_pid() {
        assert!(process_alive(std::process::id()), "el propio proceso debe estar vivo");
        assert!(!process_alive(0));
        // PID altisimo: casi seguro inexistente.
        assert!(!process_alive(4_000_000));
    }

    #[test]
    fn sanitize_cuts_binary_at_first_nul() {
        // Un ELF real empieza con \x7fELF y tiene NUL en el byte 7.
        let mut elf = b"\x7fELF\x02\x01\x01\x00".to_vec();
        elf.extend_from_slice(&[0u8; 512]);
        elf.extend_from_slice(b"basura posterior");
        let out = sanitize_tool_output(&elf);
        assert!(!out.contains("basura posterior"));
        assert!(out.len() < 16, "salida inesperadamente larga: {out:?}");
    }

    #[test]
    fn sanitize_strips_ansi_and_control_but_keeps_text() {
        let raw = b"\x1b[31mrojo\x1b[0m normal\ttab\x07bell\nlinea2";
        let out = sanitize_tool_output(raw);
        // El BEL se elimina, por eso "tab" y "bell" quedan pegados.
        assert_eq!(out, "rojo normal\ttabbell\nlinea2");
    }

    #[test]
    fn sanitize_keeps_plain_utf8_intact() {
        let raw = "acentos: ñ á é · 日本語\n".as_bytes();
        assert_eq!(sanitize_tool_output(raw), "acentos: ñ á é · 日本語\n");
    }

    #[test]
    fn clip_for_model_keeps_head_and_tail_under_budget() {
        let big = "A".repeat(10_000) + &"B".repeat(10_000) + &"C".repeat(10_000);
        let clipped = clip_for_model(&big);
        assert!(clipped.chars().count() < big.chars().count());
        assert!(clipped.starts_with("AAAA"));
        assert!(clipped.ends_with("CCCC"));
        assert!(clipped.contains("caracteres omitidos"));
    }

    #[test]
    fn clip_for_model_is_noop_below_budget() {
        let small = "hola".to_string();
        assert_eq!(clip_for_model(&small), small);
    }

    #[test]
    fn edit_and_read_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("kaede-edit-{}.txt", Uuid::new_v4()));
        write_file_content(&tmp, "alpha\nbeta\ngamma\ndelta\n", false).unwrap();
        let single = edit_file_exact(&tmp, "beta", "BETA", false).unwrap();
        assert!(single.diff.contains("-beta"));
        assert!(single.diff.contains("+BETA"));

        let multi = edit_file_multi(
            &tmp,
            &[
                EditOp {
                    target: "alpha".to_string(),
                    replacement: "ALPHA".to_string(),
                    replace_all: false,
                },
                EditOp {
                    target: "delta".to_string(),
                    replacement: "DELTA".to_string(),
                    replace_all: false,
                },
            ],
        )
        .unwrap();
        assert!(multi.diff.contains("-alpha"));
        assert!(multi.diff.contains("+DELTA"));

        let read = read_file_lines(&tmp, Some(1), Some(4)).unwrap();
        assert!(read.contains("1: ALPHA"));
        assert!(read.contains("2: BETA"));
        assert!(read.contains("4: DELTA"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn cron_parser_computes_next_slot() {
        let base = 1_700_000_000i64;
        let next = next_cron_epoch("*/15 * * * *", base).unwrap();
        assert!(next > base && next <= base + 900);
        assert_eq!(Local.timestamp_opt(next, 0).single().unwrap().minute() % 15, 0);
    }

    #[test]
    fn detects_commands_needing_detached_systemd_scope() {
        assert!(should_detach_systemd_scope(
            "systemctl --user stop kaede-agentd && sleep 1 && cp a b && systemctl --user start kaede-agentd"
        ));
        assert!(should_detach_systemd_scope("kaede restart --bin target/release/kaede"));
        assert!(!should_detach_systemd_scope("cargo test --workspace"));
    }
}
