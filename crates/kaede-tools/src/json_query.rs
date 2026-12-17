//! `json_query`: consulta y transforma JSON sin escribir Python.
//!
//! Motivo medido: 83 de los comandos bash de una sesión usaban `python3` con
//! heredoc. De esos, 15 eran para parsear JSON (`json.load` + imprimir campos)
//! y 59 para editar ficheros con `s.replace()`. Los primeros son los que esta
//! tool sustituye: escribir un heredoc de Python para leer tres campos de un
//! JSON cuesta ~200 tokens de comando y otros tantos de salida.
//!
//! Sintaxis de ruta (deliberadamente simple, no es JSONPath completo):
//! - `a.b.c`      accede a claves de objeto
//! - `a.0.b`      índice de array
//! - `a[*].name`  proyecta un campo sobre todos los elementos de un array
//! - `a.length`   longitud de array u objeto
//! - `a.keys`     claves de un objeto
//! - `$`          raíz
//!
//! Entrada: un fichero, stdin implícito no soportado (el agente pasa ruta o
//! texto inline), o el propio texto JSON.

use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;

/// Definición de la tool para el modelo.
pub fn tool_definition() -> (&'static str, &'static str, Value) {
    (
        "json_query",
        "Consulta un JSON sin escribir Python. Acepta una ruta de fichero o el JSON inline, \
         y una ruta de acceso simple: `a.b.c` (objetos), `a.0.b` (arrays), `a[*].name` \
         (proyección sobre array), `a.length`, `a.keys`, `$` (raíz). \
         Sustituye el patrón `python3 -c \"import json; ...\"` que cuesta ~200 tokens por consulta.",
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Ruta del fichero JSON. Si se omite, usa `json`."
                },
                "json": {
                    "type": "string",
                    "description": "JSON inline (alternativa a `path`)."
                },
                "query": {
                    "type": "string",
                    "description": "Ruta de acceso, p.ej. 'provider.model' o 'items[*].name'. Default '$' (raíz completa)."
                },
                "pretty": {
                    "type": "boolean",
                    "description": "Indentar la salida (default true)."
                },
                "limit": {
                    "type": "integer",
                    "description": "Máximo de elementos a devolver en proyecciones (default 50)."
                }
            }
        }),
    )
}

/// Ejecuta la tool.
pub fn call(args: &Value, cwd: &Path) -> Result<String> {
    let raw = load_input(args, cwd)?;
    let parsed: Value = serde_json::from_str(&raw).context("el contenido no es JSON válido")?;

    let query = args
        .get("query")
        .and_then(|v| v.as_str())
        .unwrap_or("$")
        .trim();
    let pretty = args.get("pretty").and_then(|v| v.as_bool()).unwrap_or(true);
    let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(50) as usize;

    let result = evaluate(&parsed, query)?;
    render(&result, pretty, limit)
}

/// Carga el JSON desde `path` o desde `json`.
fn load_input(args: &Value, cwd: &Path) -> Result<String> {
    if let Some(inline) = args.get("json").and_then(|v| v.as_str()) {
        return Ok(inline.to_string());
    }
    let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) else {
        bail!("json_query requiere 'path' o 'json'");
    };
    let path = if Path::new(raw_path).is_absolute() {
        std::path::PathBuf::from(raw_path)
    } else {
        cwd.join(raw_path)
    };
    std::fs::read_to_string(&path)
        .with_context(|| format!("no se pudo leer {}", path.display()))
}

/// Evalúa una ruta de acceso sobre el JSON.
fn evaluate(root: &Value, query: &str) -> Result<Value> {
    let q = query.trim();
    if q.is_empty() || q == "$" {
        return Ok(root.clone());
    }

    let mut current = root.clone();
    // Separar por '.' respetando `[*]`.
    for segment in q.split('.') {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }

        // Proyección: `campo[*]` o `[*]`
        if let Some(base) = seg.strip_suffix("[*]") {
            let arr = if base.is_empty() {
                current.clone()
            } else {
                current
                    .get(base)
                    .cloned()
                    .with_context(|| format!("no existe la clave '{base}'"))?
            };
            let Value::Array(items) = arr else {
                bail!("'{base}' no es un array, no se puede proyectar con [*]");
            };
            current = Value::Array(items);
            continue;
        }

        // Índice numérico.
        if let Ok(idx) = seg.parse::<usize>() {
            let Value::Array(items) = &current else {
                bail!("se esperaba un array para el índice {idx}");
            };
            current = items
                .get(idx)
                .cloned()
                .with_context(|| format!("índice {idx} fuera de rango (len {})", items.len()))?;
            continue;
        }

        // Pseudo-propiedades.
        match seg {
            "length" | "len" => {
                let n = match &current {
                    Value::Array(a) => a.len(),
                    Value::Object(o) => o.len(),
                    Value::String(s) => s.chars().count(),
                    _ => bail!("'length' solo aplica a array, objeto o string"),
                };
                current = Value::from(n);
                continue;
            }
            "keys" => {
                let Value::Object(o) = &current else {
                    bail!("'keys' solo aplica a objetos");
                };
                current = Value::Array(o.keys().map(|k| Value::String(k.clone())).collect());
                continue;
            }
            _ => {}
        }

        // Clave de objeto.
        current = current
            .get(seg)
            .cloned()
            .with_context(|| format!("no existe la clave '{seg}'"))?;
    }
    Ok(current)
}

/// Formatea el resultado para el modelo.
fn render(value: &Value, pretty: bool, limit: usize) -> Result<String> {
    // Array de escalares: una línea por elemento, más legible que JSON.
    if let Value::Array(items) = value
        && items.iter().all(|v| !v.is_object() && !v.is_array())
    {
        let total = items.len();
        let mut out = String::new();
        for item in items.iter().take(limit) {
            out.push_str(&scalar_to_string(item));
            out.push('\n');
        }
        if total > limit {
            out.push_str(&format!("… (+{} más)\n", total - limit));
        }
        return Ok(out.trim_end().to_string());
    }

    let text = if pretty {
        serde_json::to_string_pretty(value)?
    } else {
        serde_json::to_string(value)?
    };
    Ok(text)
}

fn scalar_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn eval(v: Value, q: &str) -> Result<Value> {
        evaluate(&v, q)
    }

    #[test]
    fn root_query_returns_whole_document() {
        let doc = json!({"a": 1});
        assert_eq!(eval(doc.clone(), "$").unwrap(), doc);
        assert_eq!(eval(doc.clone(), "").unwrap(), doc);
    }

    #[test]
    fn nested_object_access() {
        let doc = json!({"provider": {"model": "deepseek", "max_tokens": 943718}});
        assert_eq!(eval(doc.clone(), "provider.model").unwrap(), json!("deepseek"));
        assert_eq!(
            eval(doc, "provider.max_tokens").unwrap(),
            json!(943718)
        );
    }

    #[test]
    fn array_index_access() {
        let doc = json!({"items": [{"name": "a"}, {"name": "b"}]});
        assert_eq!(eval(doc.clone(), "items.0.name").unwrap(), json!("a"));
        assert_eq!(eval(doc, "items.1.name").unwrap(), json!("b"));
    }

    #[test]
    fn array_projection_returns_array() {
        let doc = json!({"items": [{"name": "a"}, {"name": "b"}]});
        let out = eval(doc, "items[*]").unwrap();
        assert_eq!(out, json!([{"name": "a"}, {"name": "b"}]));
    }

    #[test]
    fn length_and_keys_pseudo_properties() {
        let doc = json!({"items": [1, 2, 3], "obj": {"a": 1, "b": 2}});
        assert_eq!(eval(doc.clone(), "items.length").unwrap(), json!(3));
        assert_eq!(eval(doc.clone(), "obj.length").unwrap(), json!(2));
        let keys = eval(doc, "obj.keys").unwrap();
        assert_eq!(keys.as_array().unwrap().len(), 2);
    }

    #[test]
    fn missing_key_gives_actionable_error() {
        let doc = json!({"a": 1});
        let err = eval(doc, "nope").unwrap_err().to_string();
        assert!(err.contains("no existe la clave 'nope'"), "{err}");
    }

    #[test]
    fn index_out_of_range_is_reported() {
        let doc = json!({"items": [1]});
        let err = eval(doc, "items.5").unwrap_err().to_string();
        assert!(err.contains("fuera de rango"), "{err}");
    }

    #[test]
    fn projection_on_non_array_fails() {
        let doc = json!({"a": 1});
        let err = eval(doc, "a[*]").unwrap_err().to_string();
        assert!(err.contains("no es un array"), "{err}");
    }

    #[test]
    fn render_scalar_array_one_per_line() {
        let v = json!(["a", "b", "c"]);
        let out = render(&v, true, 50).unwrap();
        assert_eq!(out, "a\nb\nc");
    }

    #[test]
    fn render_truncates_long_arrays() {
        let v = json!((0..10).collect::<Vec<_>>());
        let out = render(&v, true, 3).unwrap();
        assert!(out.contains("(+7 más)"), "{out}");
    }

    #[test]
    fn call_reads_file_and_queries() {
        let dir = std::env::temp_dir().join(format!("kaede-jq-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("c.json");
        std::fs::write(&f, r#"{"provider":{"model":"deepseek","max_tokens":943718}}"#).unwrap();

        let out = call(&json!({"path": "c.json", "query": "provider.model"}), &dir).unwrap();
        assert_eq!(out, "\"deepseek\"");

        let out2 = call(&json!({"path": "c.json", "query": "provider.max_tokens"}), &dir).unwrap();
        assert_eq!(out2, "943718");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn call_accepts_inline_json() {
        let out = call(
            &json!({"json": r#"{"a":{"b":42}}"#, "query": "a.b"}),
            Path::new("/tmp"),
        )
        .unwrap();
        assert_eq!(out, "42");
    }

    #[test]
    fn call_rejects_invalid_json() {
        let err = call(&json!({"json": "not json"}), Path::new("/tmp")).unwrap_err();
        assert!(err.to_string().contains("no es JSON válido"), "{err}");
    }

    #[test]
    fn call_requires_path_or_json() {
        let err = call(&json!({}), Path::new("/tmp")).unwrap_err();
        assert!(err.to_string().contains("requiere 'path' o 'json'"), "{err}");
    }
}
