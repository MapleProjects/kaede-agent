//! OCR nativo en proceso, sin binarios externos.
//!
//! Motor: [`ocrs`] (detección + reconocimiento sobre `rten`, puro Rust). Los
//! dos modelos `.rten` se descargan una sola vez a
//! `<data_dir>/ocr/` y a partir de ahí el agente funciona sin red y sin
//! `tesseract` instalado en el sistema.
//!
//! Por qué no `tesseract`: era una dependencia del sistema (paquete + 50 MB de
//! `tessdata`) que podía faltar o cambiar de versión sin que el agente se
//! enterara. Aquí el motor viaja dentro del binario y los modelos viven en el
//! directorio de datos del propio agente.
//!
//! ## Uso
//!
//! ```ignore
//! let words = ocr::words_in_png(&path, (origin_x, origin_y))?;
//! let hit = ocr::find(&words, "Empezar instalación");
//! ```

use anyhow::{Context, Result, bail};
use ocrs::TextItem;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Modelos oficiales del motor (los mismos que usa el ejemplo `hello_ocr`).
/// Se descargan una vez a `<data_dir>/ocr` y quedan cacheados en local.
const DETECTION_URL: &str =
    "https://ocrs-models.s3-accelerate.amazonaws.com/text-detection.onnx";
const RECOGNITION_URL: &str =
    "https://ocrs-models.s3-accelerate.amazonaws.com/text-recognition.onnx";
const DETECTION_MODEL: &str = "text-detection.onnx";
const RECOGNITION_MODEL: &str = "text-recognition.onnx";

/// Una palabra localizada en pantalla, en coordenadas absolutas del escritorio.
#[derive(Debug, Clone)]
pub struct Word {
    pub text: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Word {
    pub fn cx(&self) -> i32 {
        self.x + self.w / 2
    }
    pub fn cy(&self) -> i32 {
        self.y + self.h / 2
    }
}

/// Directorio donde viven los modelos: `<data_dir>/ocr`.
pub fn models_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("KAEDE_OCR_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(paths) = kaede_core::KaedePaths::resolve() {
        return paths.data_dir.join("ocr");
    }
    std::env::temp_dir().join("kaede-ocr")
}

fn model_path(name: &str) -> PathBuf {
    models_dir().join(name)
}

/// Descarga un modelo si falta. Idempotente y seguro entre procesos: escribe a
/// `.part` y renombra al terminar.
async fn ensure_model(name: &str) -> Result<PathBuf> {
    let dest = model_path(name);
    if dest.exists() && std::fs::metadata(&dest).map(|m| m.len() > 1024).unwrap_or(false) {
        return Ok(dest);
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("no se pudo crear {}", parent.display()))?;
    }
    let url = if name == DETECTION_MODEL {
        DETECTION_URL
    } else {
        RECOGNITION_URL
    };
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()?;
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("no se pudo descargar {url}"))?;
    if !resp.status().is_success() {
        bail!("descarga de {url} falló con {}", resp.status());
    }
    let bytes = resp.bytes().await?;
    if bytes.len() < 1024 {
        bail!("descarga de {url} devolvió {} bytes, demasiado pequeño", bytes.len());
    }
    let tmp = dest.with_extension("part");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, &dest)?;
    Ok(dest)
}

/// Motor OCR ya cargado. Se inicializa una vez por proceso.
struct Engine {
    engine: ocrs::OcrEngine,
}

static ENGINE: OnceLock<Mutex<Option<Engine>>> = OnceLock::new();

fn engine_slot() -> &'static Mutex<Option<Engine>> {
    ENGINE.get_or_init(|| Mutex::new(None))
}

/// Carga (y si hace falta descarga) los modelos. Bloquea hasta tener el motor.
fn engine() -> Result<std::sync::MutexGuard<'static, Option<Engine>>> {
    let mut guard = engine_slot()
        .lock()
        .map_err(|_| anyhow::anyhow!("el motor OCR quedó envenenado por un pánico previo"))?;
    if guard.is_some() {
        return Ok(guard);
    }

    let det = model_path(DETECTION_MODEL);
    let rec = model_path(RECOGNITION_MODEL);
    if !det.exists() || !rec.exists() {
        // Descarga síncrona: el runtime de tokio puede no estar disponible en
        // el hilo que llama, así que se usa un runtime propio mínimo.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("no se pudo crear runtime para descargar los modelos OCR")?;
        rt.block_on(async {
            ensure_model(DETECTION_MODEL).await?;
            ensure_model(RECOGNITION_MODEL).await?;
            Ok::<(), anyhow::Error>(())
        })?;
    }

    let detection = rten::Model::load_file(&det)
        .with_context(|| format!("modelo de detección ilegible: {}", det.display()))?;
    let recognition = rten::Model::load_file(&rec)
        .with_context(|| format!("modelo de reconocimiento ilegible: {}", rec.display()))?;

    let engine = ocrs::OcrEngine::new(ocrs::OcrEngineParams {
        detection_model: Some(detection),
        recognition_model: Some(recognition),
        ..Default::default()
    })
    .map_err(|e| anyhow::anyhow!("no se pudo crear el motor OCR: {e}"))?;

    *guard = Some(Engine { engine });
    Ok(guard)
}

/// Fuerza la descarga y carga de los modelos. Devuelve la ruta del directorio.
pub fn warm_up() -> Result<PathBuf> {
    let _guard = engine()?;
    Ok(models_dir())
}

/// Ejecuta OCR sobre un PNG y devuelve las palabras con su caja, desplazadas
/// por `origin` (la esquina superior izquierda de la región capturada).
pub fn words_in_png(path: &Path, origin: (i32, i32)) -> Result<Vec<Word>> {
    let img = image::open(path)
        .with_context(|| format!("no se pudo abrir la captura {}", path.display()))?
        .into_rgb8();
    let (width, height) = img.dimensions();
    if width == 0 || height == 0 {
        bail!("la captura está vacía");
    }

    // El modelo de detección está entrenado con texto de documento: en una UI
    // con tipografía de 10-14 px apenas ve nada. Escalar x2 antes del OCR es
    // la diferencia entre leer "Localizar juego" y devolver basura.
    const UPSCALE: u32 = 2;
    let img = if UPSCALE > 1 {
        image::imageops::resize(
            &img,
            width * UPSCALE,
            height * UPSCALE,
            image::imageops::FilterType::Lanczos3,
        )
    } else {
        img
    };
    let (width, height) = img.dimensions();

    let mut guard = engine()?;
    let eng = guard
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("motor OCR no inicializado"))?;

    let source = ocrs::ImageSource::from_bytes(img.as_raw(), (width, height))
        .map_err(|e| anyhow::anyhow!("imagen no válida para OCR: {e}"))?;
    let input = eng
        .engine
        .prepare_input(source)
        .map_err(|e| anyhow::anyhow!("preprocesado OCR falló: {e}"))?;

    let word_rects = eng
        .engine
        .detect_words(&input)
        .map_err(|e| anyhow::anyhow!("detección de texto falló: {e}"))?;
    let lines = eng.engine.find_text_lines(&input, &word_rects);
    let recognized = eng
        .engine
        .recognize_text(&input, &lines)
        .map_err(|e| anyhow::anyhow!("reconocimiento de texto falló: {e}"))?;

    let mut out = Vec::new();
    for line in recognized.into_iter().flatten() {
        for word in line.words() {
            let text = word.to_string();
            if text.trim().is_empty() {
                continue;
            }
            let r = word.bounding_rect();
            // Las cajas vienen en la imagen escalada: se deshace el factor
            // antes de sumar el origen de la región capturada.
            let s = UPSCALE as i32;
            let x = r.left() / s + origin.0;
            let y = r.top() / s + origin.1;
            let w = (r.right() - r.left()) / s;
            let h = (r.bottom() - r.top()) / s;
            if w <= 0 || h <= 0 {
                continue;
            }
            out.push(Word {
                text,
                x,
                y,
                w,
                h,
            });
        }
    }
    Ok(out)
}

/// Normaliza para comparar: minúsculas, sin acentos ni signos.
pub fn fold(s: &str) -> String {
    s.chars()
        .filter_map(|c| match c {
            'á' | 'à' | 'ä' | 'â' | 'Á' | 'À' | 'Ä' | 'Â' => Some('a'),
            'é' | 'è' | 'ë' | 'ê' | 'É' | 'È' | 'Ë' | 'Ê' => Some('e'),
            'í' | 'ì' | 'ï' | 'î' | 'Í' | 'Ì' | 'Ï' | 'Î' => Some('i'),
            'ó' | 'ò' | 'ö' | 'ô' | 'Ó' | 'Ò' | 'Ö' | 'Ô' => Some('o'),
            'ú' | 'ù' | 'ü' | 'û' | 'Ú' | 'Ù' | 'Ü' | 'Û' => Some('u'),
            'ñ' | 'Ñ' => Some('n'),
            'ç' | 'Ç' => Some('c'),
            c if c.is_alphanumeric() => Some(c.to_ascii_lowercase()),
            _ => None,
        })
        .collect()
}

/// Agrupa palabras en líneas por proximidad vertical.
fn groups(words: &[Word]) -> Vec<Vec<&Word>> {
    let mut sorted: Vec<&Word> = words.iter().collect();
    sorted.sort_by_key(|w| (w.y, w.x));
    let mut out: Vec<Vec<&Word>> = Vec::new();
    for w in sorted {
        let placed = out.iter_mut().find(|line| {
            let last = line.last().unwrap();
            let tol = (last.h.max(w.h) / 2).max(4);
            (w.y - last.y).abs() <= tol
        });
        match placed {
            Some(line) => line.push(w),
            None => out.push(vec![w]),
        }
    }
    for line in out.iter_mut() {
        line.sort_by_key(|w| w.x);
    }
    out
}

/// Texto y caja que engloba un grupo de palabras de la misma línea.
fn group_text_rect(line: &[&Word]) -> (String, (i32, i32, i32, i32)) {
    let text = line
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let x0 = line.iter().map(|w| w.x).min().unwrap_or(0);
    let y0 = line.iter().map(|w| w.y).min().unwrap_or(0);
    let x1 = line.iter().map(|w| w.x + w.w).max().unwrap_or(0);
    let y1 = line.iter().map(|w| w.y + w.h).max().unwrap_or(0);
    (text, (x0, y0, x1 - x0, y1 - y0))
}

/// Líneas de texto con su caja, en orden de lectura.
fn lines(words: &[Word]) -> Vec<(String, (i32, i32, i32, i32))> {
    groups(words)
        .into_iter()
        .map(|line| group_text_rect(&line))
        .collect()
}

/// Busca `needle` y devuelve el centro del mejor acierto.
///
/// Primero intenta la frase completa sobre las líneas (así "Empezar
/// instalación" acierta aunque el OCR la parta en dos palabras) y, si no hay
/// suerte, cae a palabra suelta. Prefiere coincidencia exacta sobre parcial.
/// Resultado de una búsqueda: centro, texto encontrado y si la coincidencia
/// fue exacta (la palabra/línea es igual al texto pedido) o solo parcial.
pub struct Hit {
    pub x: i32,
    pub y: i32,
    pub text: String,
    pub exact: bool,
}

/// Igual que [`find`] pero informa de si la coincidencia fue exacta.
pub fn find_hit(words: &[Word], needle: &str) -> Option<Hit> {
    let (x, y, text, exact) = find_inner(words, needle)?;
    Some(Hit { x, y, text, exact })
}

/// Compatibilidad: solo el centro y el texto.
pub fn find(words: &[Word], needle: &str) -> Option<(i32, i32, String)> {
    find_inner(words, needle).map(|(x, y, t, _)| (x, y, t))
}

fn find_inner(words: &[Word], needle: &str) -> Option<(i32, i32, String, bool)> {
    let needle_f = fold(needle);
    if needle_f.is_empty() {
        return None;
    }

    // 1) Palabra suelta que contenga el texto: el caso más común en una UI
    //    (un botón = una palabra). Se prefiere la coincidencia exacta.
    let mut best_word: Option<(i32, i32, String, bool)> = None;
    for w in words {
        let wf = fold(&w.text);
        if wf.contains(&needle_f) {
            let exact = wf == needle_f;
            let better = match &best_word {
                None => true,
                Some((_, _, _, be)) => exact && !*be,
            };
            if better {
                best_word = Some((w.cx(), w.cy(), w.text.clone(), exact));
            }
        }
    }
    if let Some((x, y, t, true)) = best_word.clone() {
        return Some((x, y, t, true));
    }

    // 2) Frase repartida en varias palabras de la misma línea: se localiza la
    //    subcadena y se devuelve el centro de ESAS palabras, no el de la línea
    //    entera (si no, el clic cae entre dos elementos).
    for line in groups(words) {
        let (text, _) = group_text_rect(&line);
        let line_f = fold(&text);
        let Some(pos) = line_f.find(&needle_f) else {
            continue;
        };
        let end = pos + needle_f.len();
        let mut acc = 0usize;
        let mut hit: Vec<&Word> = Vec::new();
        for w in &line {
            let wf = fold(&w.text);
            if wf.is_empty() {
                continue;
            }
            let start = acc;
            let stop = acc + wf.len();
            if stop > pos && start < end {
                hit.push(w);
            }
            acc = stop;
        }
        if !hit.is_empty() {
            let x0 = hit.iter().map(|w| w.x).min().unwrap_or(0);
            let y0 = hit.iter().map(|w| w.y).min().unwrap_or(0);
            let x1 = hit.iter().map(|w| w.x + w.w).max().unwrap_or(0);
            let y1 = hit.iter().map(|w| w.y + w.h).max().unwrap_or(0);
            return Some(((x0 + x1) / 2, (y0 + y1) / 2, text, false));
        }
    }

    best_word.map(|(x, y, t, e)| (x, y, t, e))
}

/// Texto visible, para poder decirle al modelo qué hay en pantalla cuando no
/// encuentra lo que busca.
pub fn visible_text(words: &[Word], max_lines: usize) -> String {
    lines(words)
        .into_iter()
        .take(max_lines)
        .map(|(t, _)| t)
        .collect::<Vec<_>>()
        .join(" | ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_strips_accents_and_case() {
        assert_eq!(fold("Empezar Instalación"), "empezarinstalacion");
        assert_eq!(fold("¿Ya está?"), "yaesta");
    }

    #[test]
    fn find_prefers_exact_line_over_partial_word() {
        let words = vec![
            Word {
                text: "Instalación".into(),
                x: 0,
                y: 0,
                w: 100,
                h: 20,
            },
            Word {
                text: "Empezar".into(),
                x: 0,
                y: 40,
                w: 80,
                h: 20,
            },
            Word {
                text: "instalación".into(),
                x: 90,
                y: 40,
                w: 100,
                h: 20,
            },
        ];
        let (x, y, text) = find(&words, "Empezar instalación").expect("debe encontrar la línea");
        assert_eq!(text, "Empezar instalación");
        assert_eq!(y, 50);
        assert!(x > 0);
    }

    #[test]
    fn find_returns_none_when_absent() {
        let words = vec![Word {
            text: "Cancelar".into(),
            x: 0,
            y: 0,
            w: 50,
            h: 10,
        }];
        assert!(find(&words, "Reparar").is_none());
    }
}
