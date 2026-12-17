//! Extractor de símbolos por lenguaje.
//!
//! No se usa tree-sitter a propósito: añadir gramáticas para 20 lenguajes
//! costaría decenas de MB de binario y tiempo de compilación. Para el grafo de
//! navegación basta con reconocer declaraciones por patrón, que es lo que el
//! agente necesita para saltar a un símbolo o ver quién llama a quién.
//!
//! El extractor es conservador: prefiere no encontrar un símbolo a inventarlo.
//! Cada lenguaje tiene su propia función y todas devuelven `Vec<Symbol>` con
//! líneas 1-based.

use crate::codebase_engine::{Relation, Symbol, language_of};
use std::path::Path;

/// Extrae símbolos y relaciones de un fichero.
pub fn extract(path: &Path, rel_path: &str, content: &str) -> (Vec<Symbol>, Vec<Relation>) {
    let lang = language_of(path);
    let mut symbols = match lang {
        "Rust" => extract_rust(rel_path, content),
        "Go" => extract_go(rel_path, content),
        "Python" => extract_python(rel_path, content),
        "JavaScript" | "TypeScript" => extract_js(rel_path, content),
        "Java" | "Kotlin" | "C#" => extract_jvm(rel_path, content),
        "C" | "C++" => extract_c(rel_path, content),
        "Ruby" => extract_ruby(rel_path, content),
        "PHP" => extract_php(rel_path, content),
        "Shell" => extract_shell(rel_path, content),
        _ => Vec::new(),
    };

    // El fichero siempre es un nodo: permite CONTAINS_FILE y navegación.
    symbols.push(Symbol {
        label: "File".to_string(),
        name: path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| rel_path.to_string()),
        qualified_name: rel_path.to_string(),
        file_path: rel_path.to_string(),
        start_line: 1,
        end_line: content.lines().count().max(1),
        signature: String::new(),
    });

    let relations = extract_relations(rel_path, content, &symbols, lang);
    (symbols, relations)
}

/// Extrae imports y llamadas aproximadas.
fn extract_relations(
    rel_path: &str,
    content: &str,
    symbols: &[Symbol],
    lang: &str,
) -> Vec<Relation> {
    let mut rels = Vec::new();

    // IMPORTS: cada símbolo del fichero importa el módulo destino.
    let import_re = match lang {
        "Rust" => Some(r"^\s*use\s+([a-zA-Z0-9_:]+)"),
        "Python" => Some(r"^\s*(?:from\s+([a-zA-Z0-9_.]+)\s+import|import\s+([a-zA-Z0-9_.]+))"),
        "Go" => Some(r#"^\s*(?:import\s+)?"([a-zA-Z0-9_./-]+)"\s*$"#),
        "JavaScript" | "TypeScript" => {
            Some(r#"^\s*import\s+.*?from\s+['"]([^'"]+)['"]"#)
        }
        _ => None,
    };
    if let Some(pattern) = import_re
        && let Ok(re) = regex::Regex::new(pattern)
    {
        for line in content.lines() {
            if let Some(caps) = re.captures(line) {
                let target = caps
                    .get(1)
                    .or_else(|| caps.get(2))
                    .map(|m| m.as_str().to_string())
                    .unwrap_or_default();
                if !target.is_empty() {
                    rels.push(Relation {
                        source_qn: rel_path.to_string(),
                        target_qn: target,
                        kind: "IMPORTS".to_string(),
                    });
                }
            }
        }
    }

    // CALLS: para cada símbolo, busca invocaciones de otros símbolos del mismo
    // fichero dentro de su rango de líneas. Es una aproximación textual, pero
    // suficiente para responder "quién llama a esto" en el mismo módulo.
    let lines: Vec<&str> = content.lines().collect();
    for s in symbols {
        if s.label == "File" {
            continue;
        }
        let from = s.start_line.saturating_sub(1).min(lines.len());
        let to = s.end_line.min(lines.len());
        let body = lines[from..to].join("\n");
        for other in symbols {
            if other.qualified_name == s.qualified_name || other.label == "File" {
                continue;
            }
            // Busca `nombre(` para no confundir con la declaración propia.
            let needle = format!("{}(", other.name);
            if body.contains(&needle) {
                rels.push(Relation {
                    source_qn: s.qualified_name.clone(),
                    target_qn: other.qualified_name.clone(),
                    kind: "CALLS".to_string(),
                });
            }
        }
    }

    rels
}

/// Encuentra el final de un bloque contando llaves desde `start`.
fn block_end(lines: &[&str], start: usize) -> usize {
    let mut depth = 0i32;
    let mut opened = false;
    for (i, line) in lines.iter().enumerate().skip(start) {
        for ch in line.chars() {
            match ch {
                '{' => {
                    depth += 1;
                    opened = true;
                }
                '}' => depth -= 1,
                _ => {}
            }
        }
        if opened && depth <= 0 {
            return i + 1;
        }
    }
    lines.len()
}

fn extract_rust(rel_path: &str, content: &str) -> Vec<Symbol> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::new();
    let mut module_stack: Vec<String> = Vec::new();

    let fn_re = regex::Regex::new(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([a-zA-Z0-9_]+)").unwrap();
    let struct_re = regex::Regex::new(r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([a-zA-Z0-9_]+)").unwrap();
    let enum_re = regex::Regex::new(r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([a-zA-Z0-9_]+)").unwrap();
    let trait_re = regex::Regex::new(r"^\s*(?:pub(?:\([^)]*\))?\s+)?trait\s+([a-zA-Z0-9_]+)").unwrap();
    let impl_re = regex::Regex::new(r"^\s*impl(?:<[^>]*>)?\s+(?:[A-Za-z0-9_:<>]+\s+for\s+)?([A-Za-z0-9_]+)").unwrap();
    let mod_re = regex::Regex::new(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([a-zA-Z0-9_]+)").unwrap();
    let const_re = regex::Regex::new(r"^\s*(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z0-9_]{2,})").unwrap();

    let mut current_impl: Option<String> = None;
    let mut impl_depth_end = 0usize;

    for (i, line) in lines.iter().enumerate() {
        let line_no = i + 1;

        if let Some(caps) = mod_re.captures(line) {
            let name = caps[1].to_string();
            module_stack.push(name.clone());
            out.push(Symbol {
                label: "Module".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
            continue;
        }

        if let Some(caps) = impl_re.captures(line) {
            let name = caps[1].to_string();
            current_impl = Some(name.clone());
            impl_depth_end = block_end(&lines, i);
            continue;
        }
        if current_impl.is_some() && line_no > impl_depth_end {
            current_impl = None;
        }

        if let Some(caps) = fn_re.captures(line) {
            let name = caps[1].to_string();
            let (label, qn) = match &current_impl {
                Some(ty) => (
                    "Method",
                    format!("{rel_path}::{ty}::{name}"),
                ),
                None => ("Function", format!("{rel_path}::{name}")),
            };
            out.push(Symbol {
                label: label.to_string(),
                name,
                qualified_name: qn,
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
            continue;
        }

        for (re, label) in [
            (&struct_re, "Struct"),
            (&enum_re, "Enum"),
            (&trait_re, "Trait"),
        ] {
            if let Some(caps) = re.captures(line) {
                let name = caps[1].to_string();
                out.push(Symbol {
                    label: label.to_string(),
                    name: name.clone(),
                    qualified_name: format!("{rel_path}::{name}"),
                    file_path: rel_path.to_string(),
                    start_line: line_no,
                    end_line: block_end(&lines, i),
                    signature: line.trim().to_string(),
                });
                break;
            }
        }

        if let Some(caps) = const_re.captures(line) {
            let name = caps[1].to_string();
            out.push(Symbol {
                label: "Constant".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: line_no,
                signature: line.trim().to_string(),
            });
        }
    }
    out
}

fn extract_go(rel_path: &str, content: &str) -> Vec<Symbol> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::new();
    let fn_re = regex::Regex::new(r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z0-9_]+)").unwrap();
    let type_re = regex::Regex::new(r"^type\s+([A-Za-z0-9_]+)\s+(struct|interface)").unwrap();

    for (i, line) in lines.iter().enumerate() {
        let line_no = i + 1;
        if let Some(caps) = fn_re.captures(line) {
            let name = caps[1].to_string();
            let is_method = line.contains(") ") && line.starts_with("func (");
            out.push(Symbol {
                label: if is_method { "Method" } else { "Function" }.to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
        } else if let Some(caps) = type_re.captures(line) {
            let name = caps[1].to_string();
            let label = if &caps[2] == "interface" { "Interface" } else { "Struct" };
            out.push(Symbol {
                label: label.to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
        }
    }
    out
}

fn extract_python(rel_path: &str, content: &str) -> Vec<Symbol> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::new();
    let def_re = regex::Regex::new(r"^(\s*)(?:async\s+)?def\s+([a-zA-Z0-9_]+)").unwrap();
    let class_re = regex::Regex::new(r"^(\s*)class\s+([a-zA-Z0-9_]+)").unwrap();

    let mut class_stack: Vec<(usize, String)> = Vec::new();

    for (i, line) in lines.iter().enumerate() {
        let line_no = i + 1;
        let indent = line.len() - line.trim_start().len();

        // Salir de clases cuyo bloque ya terminó.
        while let Some((cls_indent, _)) = class_stack.last() {
            if indent <= *cls_indent && !line.trim().is_empty() {
                class_stack.pop();
            } else {
                break;
            }
        }

        if let Some(caps) = class_re.captures(line) {
            let name = caps[2].to_string();
            class_stack.push((indent, name.clone()));
            out.push(Symbol {
                label: "Class".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: python_block_end(&lines, i, indent),
                signature: line.trim().to_string(),
            });
            continue;
        }

        if let Some(caps) = def_re.captures(line) {
            let name = caps[2].to_string();
            let (label, qn) = match class_stack.last() {
                Some((_, cls)) => ("Method", format!("{rel_path}::{cls}::{name}")),
                None => ("Function", format!("{rel_path}::{name}")),
            };
            out.push(Symbol {
                label: label.to_string(),
                name,
                qualified_name: qn,
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: python_block_end(&lines, i, indent),
                signature: line.trim().to_string(),
            });
        }
    }
    out
}

/// Fin de bloque en Python: la primera línea con indentación <= a la inicial.
fn python_block_end(lines: &[&str], start: usize, indent: usize) -> usize {
    for (i, line) in lines.iter().enumerate().skip(start + 1) {
        if line.trim().is_empty() {
            continue;
        }
        let cur = line.len() - line.trim_start().len();
        if cur <= indent {
            return i;
        }
    }
    lines.len()
}

fn extract_js(rel_path: &str, content: &str) -> Vec<Symbol> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::new();
    let fn_re = regex::Regex::new(
        r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z0-9_$]+)",
    )
    .unwrap();
    let arrow_re = regex::Regex::new(
        r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z0-9_$]+)\s*=\s*(?:async\s*)?\(",
    )
    .unwrap();
    let class_re =
        regex::Regex::new(r"^\s*(?:export\s+)?(?:default\s+)?class\s+([A-Za-z0-9_$]+)").unwrap();
    let method_re = regex::Regex::new(r"^\s{2,}(?:async\s+)?([A-Za-z0-9_$]+)\s*\([^)]*\)\s*\{").unwrap();

    let mut class_end = 0usize;
    let mut in_class: Option<String> = None;

    for (i, line) in lines.iter().enumerate() {
        let line_no = i + 1;
        if in_class.is_some() && line_no > class_end {
            in_class = None;
        }

        if let Some(caps) = class_re.captures(line) {
            let name = caps[1].to_string();
            class_end = block_end(&lines, i);
            in_class = Some(name.clone());
            out.push(Symbol {
                label: "Class".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: class_end,
                signature: line.trim().to_string(),
            });
            continue;
        }

        if let Some(caps) = fn_re.captures(line) {
            let name = caps[1].to_string();
            out.push(Symbol {
                label: "Function".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
            continue;
        }

        if let Some(caps) = arrow_re.captures(line) {
            let name = caps[1].to_string();
            out.push(Symbol {
                label: "Function".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
            continue;
        }

        if let Some(ref cls) = in_class
            && let Some(caps) = method_re.captures(line)
        {
            let name = caps[1].to_string();
            if !matches!(name.as_str(), "if" | "for" | "while" | "switch" | "catch") {
                out.push(Symbol {
                    label: "Method".to_string(),
                    name: name.clone(),
                    qualified_name: format!("{rel_path}::{cls}::{name}"),
                    file_path: rel_path.to_string(),
                    start_line: line_no,
                    end_line: block_end(&lines, i),
                    signature: line.trim().to_string(),
                });
            }
        }
    }
    out
}

fn extract_jvm(rel_path: &str, content: &str) -> Vec<Symbol> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::new();
    let class_re = regex::Regex::new(
        r"^\s*(?:public|private|protected|internal|abstract|final|sealed|data|open|\s)*\s*(?:class|interface|enum|object|record)\s+([A-Za-z0-9_]+)",
    )
    .unwrap();
    let method_re = regex::Regex::new(
        r"^\s*(?:public|private|protected|internal|static|final|abstract|override|suspend|async|\s)+[\w<>\[\],.? ]+\s+([A-Za-z0-9_]+)\s*\(",
    )
    .unwrap();

    let mut class_end = 0usize;
    let mut in_class: Option<String> = None;

    for (i, line) in lines.iter().enumerate() {
        let line_no = i + 1;
        if in_class.is_some() && line_no > class_end {
            in_class = None;
        }
        if let Some(caps) = class_re.captures(line) {
            let name = caps[1].to_string();
            class_end = block_end(&lines, i);
            in_class = Some(name.clone());
            out.push(Symbol {
                label: "Class".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: class_end,
                signature: line.trim().to_string(),
            });
            continue;
        }
        if let Some(ref cls) = in_class
            && let Some(caps) = method_re.captures(line)
        {
            let name = caps[1].to_string();
            if !matches!(name.as_str(), "if" | "for" | "while" | "switch" | "return" | "new") {
                out.push(Symbol {
                    label: "Method".to_string(),
                    name: name.clone(),
                    qualified_name: format!("{rel_path}::{cls}::{name}"),
                    file_path: rel_path.to_string(),
                    start_line: line_no,
                    end_line: block_end(&lines, i),
                    signature: line.trim().to_string(),
                });
            }
        }
    }
    out
}

fn extract_c(rel_path: &str, content: &str) -> Vec<Symbol> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::new();
    // Tipo de retorno + nombre + paréntesis, sin punto y coma al final.
    let fn_re = regex::Regex::new(
        r"^[A-Za-z_][\w\s*&:<>,]*\s+\**([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*$",
    )
    .unwrap();
    let struct_re =
        regex::Regex::new(r"^\s*(?:typedef\s+)?(?:struct|class|union)\s+([A-Za-z0-9_]+)").unwrap();

    for (i, line) in lines.iter().enumerate() {
        let line_no = i + 1;
        if let Some(caps) = struct_re.captures(line) {
            let name = caps[1].to_string();
            out.push(Symbol {
                label: "Struct".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
            continue;
        }
        if let Some(caps) = fn_re.captures(line) {
            let name = caps[1].to_string();
            if matches!(name.as_str(), "if" | "for" | "while" | "switch" | "return") {
                continue;
            }
            out.push(Symbol {
                label: "Function".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
        }
    }
    out
}

fn extract_ruby(rel_path: &str, content: &str) -> Vec<Symbol> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::new();
    let def_re = regex::Regex::new(r"^\s*def\s+(?:self\.)?([a-zA-Z0-9_?!]+)").unwrap();
    let class_re = regex::Regex::new(r"^\s*(?:class|module)\s+([A-Za-z0-9_:]+)").unwrap();

    for (i, line) in lines.iter().enumerate() {
        let line_no = i + 1;
        if let Some(caps) = class_re.captures(line) {
            let name = caps[1].to_string();
            out.push(Symbol {
                label: "Class".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: ruby_block_end(&lines, i),
                signature: line.trim().to_string(),
            });
        } else if let Some(caps) = def_re.captures(line) {
            let name = caps[1].to_string();
            out.push(Symbol {
                label: "Method".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: ruby_block_end(&lines, i),
                signature: line.trim().to_string(),
            });
        }
    }
    out
}

fn ruby_block_end(lines: &[&str], start: usize) -> usize {
    let mut depth = 0i32;
    for (i, line) in lines.iter().enumerate().skip(start) {
        let t = line.trim();
        if t.starts_with("def ")
            || t.starts_with("class ")
            || t.starts_with("module ")
            || t.starts_with("if ")
            || t.starts_with("do ")
            || t.ends_with(" do")
        {
            depth += 1;
        }
        if t == "end" || t.starts_with("end ") {
            depth -= 1;
            if depth <= 0 {
                return i + 1;
            }
        }
    }
    lines.len()
}

fn extract_php(rel_path: &str, content: &str) -> Vec<Symbol> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::new();
    let fn_re = regex::Regex::new(
        r"^\s*(?:public|private|protected|static|final|abstract|\s)*function\s+([A-Za-z0-9_]+)",
    )
    .unwrap();
    let class_re =
        regex::Regex::new(r"^\s*(?:final\s+|abstract\s+)?(?:class|interface|trait)\s+([A-Za-z0-9_]+)")
            .unwrap();

    for (i, line) in lines.iter().enumerate() {
        let line_no = i + 1;
        if let Some(caps) = class_re.captures(line) {
            let name = caps[1].to_string();
            out.push(Symbol {
                label: "Class".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
        } else if let Some(caps) = fn_re.captures(line) {
            let name = caps[1].to_string();
            out.push(Symbol {
                label: "Function".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: line_no,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
        }
    }
    out
}

fn extract_shell(rel_path: &str, content: &str) -> Vec<Symbol> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::new();
    let fn_re = Regex::new(r"^\s*(?:function\s+)?([A-Za-z0-9_]+)\s*\(\)\s*\{").unwrap();

    for (i, line) in lines.iter().enumerate() {
        if let Some(caps) = fn_re.captures(line) {
            let name = caps[1].to_string();
            out.push(Symbol {
                label: "Function".to_string(),
                name: name.clone(),
                qualified_name: format!("{rel_path}::{name}"),
                file_path: rel_path.to_string(),
                start_line: i + 1,
                end_line: block_end(&lines, i),
                signature: line.trim().to_string(),
            });
        }
    }
    out
}

use regex::Regex;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn names(syms: &[Symbol]) -> Vec<String> {
        syms.iter().map(|s| s.name.clone()).collect()
    }

    #[test]
    fn extracts_rust_functions_structs_and_methods() {
        let src = r#"
pub struct Config {
    pub name: String,
}

impl Config {
    pub fn new() -> Self {
        Config { name: String::new() }
    }
    fn helper(&self) {}
}

pub fn standalone() {}

pub const MAX: usize = 10;
"#;
        let (syms, _) = extract(&PathBuf::from("a.rs"), "a.rs", src);
        let n = names(&syms);
        assert!(n.contains(&"Config".to_string()), "{n:?}");
        assert!(n.contains(&"new".to_string()), "{n:?}");
        assert!(n.contains(&"helper".to_string()), "{n:?}");
        assert!(n.contains(&"standalone".to_string()), "{n:?}");
        assert!(n.contains(&"MAX".to_string()), "{n:?}");

        // new es Method (dentro de impl), standalone es Function.
        let new = syms.iter().find(|s| s.name == "new").unwrap();
        assert_eq!(new.label, "Method");
        assert!(new.qualified_name.contains("Config"));
        let standalone = syms.iter().find(|s| s.name == "standalone").unwrap();
        assert_eq!(standalone.label, "Function");
    }

    #[test]
    fn extracts_python_classes_and_methods() {
        let src = r#"
class Engine:
    def __init__(self):
        pass

    def run(self):
        return 1

def top_level():
    pass
"#;
        let (syms, _) = extract(&PathBuf::from("a.py"), "a.py", src);
        let n = names(&syms);
        assert!(n.contains(&"Engine".to_string()), "{n:?}");
        assert!(n.contains(&"run".to_string()), "{n:?}");
        assert!(n.contains(&"top_level".to_string()), "{n:?}");
        let run = syms.iter().find(|s| s.name == "run").unwrap();
        assert_eq!(run.label, "Method");
        assert!(run.qualified_name.contains("Engine"));
    }

    #[test]
    fn extracts_go_functions_and_types() {
        let src = r#"
package main

type Server struct {
    Port int
}

func NewServer() *Server {
    return &Server{}
}

func (s *Server) Start() {}
"#;
        let (syms, _) = extract(&PathBuf::from("a.go"), "a.go", src);
        let n = names(&syms);
        assert!(n.contains(&"Server".to_string()), "{n:?}");
        assert!(n.contains(&"NewServer".to_string()), "{n:?}");
        assert!(n.contains(&"Start".to_string()), "{n:?}");
        let start = syms.iter().find(|s| s.name == "Start").unwrap();
        assert_eq!(start.label, "Method");
    }

    #[test]
    fn extracts_js_functions_and_classes() {
        let src = r#"
export function doThing() {}

const arrowFn = () => {};

export class Widget {
  render() {}
}
"#;
        let (syms, _) = extract(&PathBuf::from("a.ts"), "a.ts", src);
        let n = names(&syms);
        assert!(n.contains(&"doThing".to_string()), "{n:?}");
        assert!(n.contains(&"arrowFn".to_string()), "{n:?}");
        assert!(n.contains(&"Widget".to_string()), "{n:?}");
        assert!(n.contains(&"render".to_string()), "{n:?}");
    }

    #[test]
    fn always_emits_a_file_node() {
        let (syms, _) = extract(&PathBuf::from("x.rs"), "src/x.rs", "fn a() {}");
        let file = syms.iter().find(|s| s.label == "File").unwrap();
        assert_eq!(file.qualified_name, "src/x.rs");
        assert_eq!(file.start_line, 1);
    }

    #[test]
    fn extracts_imports_as_relations() {
        let src = "use crate::config::Config;\nuse std::path::Path;\n\nfn a() {}\n";
        let (_, rels) = extract(&PathBuf::from("a.rs"), "a.rs", src);
        let imports: Vec<&Relation> = rels.iter().filter(|r| r.kind == "IMPORTS").collect();
        assert!(imports.len() >= 2, "esperaba 2 imports, hubo {}", imports.len());
        assert!(imports.iter().any(|r| r.target_qn.contains("config")));
    }

    #[test]
    fn extracts_calls_within_file() {
        let src = r#"
fn helper() {}

fn caller() {
    helper();
}
"#;
        let (_, rels) = extract(&PathBuf::from("a.rs"), "a.rs", src);
        let calls: Vec<&Relation> = rels.iter().filter(|r| r.kind == "CALLS").collect();
        assert!(
            calls.iter().any(|r| r.source_qn.contains("caller") && r.target_qn.contains("helper")),
            "no detecto caller->helper: {calls:?}"
        );
    }

    #[test]
    fn unknown_language_yields_only_file_node() {
        let (syms, _) = extract(&PathBuf::from("a.xyz"), "a.xyz", "whatever");
        assert_eq!(syms.len(), 1);
        assert_eq!(syms[0].label, "File");
    }

    #[test]
    fn block_end_handles_nested_braces() {
        let lines = vec!["fn a() {", "  if x {", "    y();", "  }", "}"];
        assert_eq!(block_end(&lines, 0), 5);
    }
}
