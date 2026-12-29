//! El bloqueador de anuncios propio del navegador (Vivaldi), por sitio.
//!
//! Vivaldi trae un ad blocker integrado que no es una extensión: no aparece en
//! `chrome.management`, no se puede apagar con uBlock y su estado no vive en
//! `Preferences` (Vivaldi lo reescribe al cerrar). El estado real está en
//! `~/.config/vivaldi/Default/AdBlockState`, y la única forma de cambiarlo en
//! caliente es la API interna `vivaldi.contentBlocking`, que solo existe en la
//! página de UI del propio navegador (`chrome-extension://<vivaldi>/window.html`).
//!
//! Por eso este módulo no toca ficheros: se conecta por CDP a esa página de UI
//! y llama a la API. Así el cambio queda en memoria y en disco a la vez, sin
//! reiniciar y sin que el usuario toque `vivaldi://settings`.
//!
//! Lo que se guarda por dominio es un override de categoría:
//!   - `{}`  → sin bloqueo (la categoría vacía significa "off")
//!   - `{"blocking_category":"ad_blocking_1"}` → nivel por defecto
//!
//! Y hay que apagar además el bloqueo de documento y de primera parte, que son
//! los que rompen los protectores de enlaces (financialtrust y compañía).

use anyhow::{Result, anyhow};
use serde_json::Value;

use super::browser::{Browser, Kind};
use super::cdp::Cdp;

/// Id de la extensión interna de Vivaldi que sirve la UI del navegador.
const VIVALDI_UI: &str = "mpognobbkildjkofajifpdfhcoklimli";

/// Página de UI donde vive `vivaldi.contentBlocking`.
const UI_PAGE: &str = "window.html";

/// Devuelve el target de la UI de Vivaldi, o un error explicando por qué no hay.
async fn ui_target(b: &Browser) -> Result<String> {
    if b.kind != Kind::Vivaldi {
        return Err(anyhow!(
            "el bloqueador integrado solo existe en Vivaldi (navegador actual: {})",
            b.kind.name()
        ));
    }
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()?;
    let v: Value = client
        .get(format!("http://127.0.0.1:{}/json/list", b.port))
        .send()
        .await?
        .json()
        .await?;
    for t in v.as_array().cloned().unwrap_or_default() {
        let url = t.get("url").and_then(Value::as_str).unwrap_or("");
        if url.contains(VIVALDI_UI) && url.contains(UI_PAGE) {
            if let Some(ws) = t.get("webSocketDebuggerUrl").and_then(Value::as_str) {
                return Ok(ws.to_string());
            }
        }
    }
    Err(anyhow!(
        "no encuentro la página de UI de Vivaldi ({VIVALDI_UI}/{UI_PAGE}); \
         ¿está la ventana del navegador abierta?"
    ))
}

/// Ejecuta una expresión que devuelve una promesa y espera su valor.
async fn eval_promise(cdp: &Cdp, expr: &str) -> Result<Value> {
    cdp.eval(expr).await
}

/// Lista las excepciones por dominio que hay puestas ahora mismo.
pub async fn list(b: &Browser) -> Result<String> {
    let ws = ui_target(b).await?;
    let cdp = Cdp::connect(&ws).await?;
    let v = eval_promise(
        &cdp,
        r#"new Promise(r => vivaldi.contentBlocking.getAllBlockingCategoryOverrides(
              "ad_blocking", x => r(JSON.stringify(x))))"#,
    )
    .await?;
    let arr: Vec<Value> = serde_json::from_str(v.as_str().unwrap_or("[]")).unwrap_or_default();
    if arr.is_empty() {
        return Ok("sin excepciones por sitio: el bloqueador aplica el nivel global".into());
    }
    let mut out = String::from("excepciones por sitio (ad_blocking):\n");
    for e in arr {
        let domain = e.get("domain").and_then(Value::as_str).unwrap_or("?");
        let cat = e
            .get("selected_category")
            .and_then(|c| c.get("blocking_category"))
            .and_then(Value::as_str)
            .unwrap_or("off (sin bloqueo)");
        out.push_str(&format!("  {domain} → {cat}\n"));
    }
    Ok(out)
}

/// Apaga o restaura el bloqueador para un dominio.
///
/// `off = true` deja el dominio sin bloqueo (categoría vacía) y apaga también
/// el bloqueo de documento y de primera parte, que son los que hacen que un
/// protector de enlaces se delate. `off = false` vuelve al nivel por defecto.
pub async fn set(b: &Browser, domain: &str, off: bool) -> Result<String> {
    let domain = domain.trim().trim_start_matches("http://").trim_start_matches("https://");
    let domain = domain.split('/').next().unwrap_or(domain);
    if domain.is_empty() {
        return Err(anyhow!("adblock necesita text=<dominio>"));
    }
    let ws = ui_target(b).await?;
    let cdp = Cdp::connect(&ws).await?;
    let d = serde_json::to_string(domain)?;

    let expr = if off {
        format!(
            r#"new Promise(r => {{
                 const d = {d};
                 vivaldi.contentBlocking.overrideBlockingCategoryForDomain("ad_blocking", d, {{}}, () => {{
                   vivaldi.contentBlocking.overrideDocumentBlockingForDomain(d, true, () => {{
                     vivaldi.contentBlocking.overrideFirstPartyBlockingForDomain(d, true, () => r("ok"));
                   }});
                 }});
               }})"#
        )
    } else {
        format!(
            r#"new Promise(r => {{
                 const d = {d};
                 vivaldi.contentBlocking.overrideBlockingCategoryForDomain(
                   "ad_blocking", d, {{blocking_category: "ad_blocking_1"}}, () => {{
                     vivaldi.contentBlocking.overrideDocumentBlockingForDomain(d, false, () => {{
                       vivaldi.contentBlocking.overrideFirstPartyBlockingForDomain(d, false, () => r("ok"));
                     }});
                   }});
               }})"#
        )
    };
    let v = eval_promise(&cdp, &expr).await?;
    if v.as_str() != Some("ok") {
        return Err(anyhow!("Vivaldi no confirmó el cambio: {v}"));
    }
    // Comprobar de verdad: releer el override y ver qué categoría quedó.
    let check = eval_promise(
        &cdp,
        r#"new Promise(r => vivaldi.contentBlocking.getAllBlockingCategoryOverrides(
              "ad_blocking", x => r(JSON.stringify(x))))"#,
    )
    .await?;
    let arr: Vec<Value> = serde_json::from_str(check.as_str().unwrap_or("[]")).unwrap_or_default();
    let got = arr
        .iter()
        .find(|e| e.get("domain").and_then(Value::as_str) == Some(domain))
        .map(|e| {
            e.get("selected_category")
                .and_then(|c| c.get("blocking_category"))
                .and_then(Value::as_str)
                .unwrap_or("off")
                .to_string()
        })
        .unwrap_or_else(|| "sin override".into());
    Ok(format!(
        "adblock {domain}: {} (categoría ahora: {got})",
        if off { "desactivado" } else { "restaurado al nivel por defecto" }
    ))
}

/// Atajo: apaga el bloqueador para todos los dominios que aparezcan en una URL
/// o lista separada por comas. Devuelve el resumen de lo aplicado.
pub async fn set_many(b: &Browser, domains: &str, off: bool) -> Result<String> {
    let mut out = String::new();
    for d in domains.split(',') {
        let d = d.trim();
        if d.is_empty() {
            continue;
        }
        out.push_str(&set(b, d, off).await?);
        out.push('\n');
    }
    if out.is_empty() {
        return Err(anyhow!("adblock necesita al menos un dominio"));
    }
    Ok(out)
}

/// Estado global del bloqueador (nivel por defecto).
pub async fn global(b: &Browser) -> Result<String> {
    let ws = ui_target(b).await?;
    let cdp = Cdp::connect(&ws).await?;
    let v = eval_promise(
        &cdp,
        r#"new Promise(r => vivaldi.contentBlocking.getGlobalBlockingCategories(
              x => r(JSON.stringify(x))))"#,
    )
    .await?;
    let arr: Vec<Value> = serde_json::from_str(v.as_str().unwrap_or("[]")).unwrap_or_default();
    let mut out = String::from("nivel global del bloqueador:\n");
    for e in arr {
        let group = e.get("group").and_then(Value::as_str).unwrap_or("?");
        let cat = e
            .get("selected_category")
            .and_then(|c| c.get("blocking_category"))
            .and_then(Value::as_str)
            .unwrap_or("off");
        out.push_str(&format!("  {group} → {cat}\n"));
    }
    Ok(out)
}

/// Despacho desde la tool `web`.
pub async fn dispatch(b: &Browser, a: &Value) -> Result<String> {
    let domain = a.get("text").and_then(Value::as_str).unwrap_or("").trim();
    let width = a.get("width").and_then(|v| v.as_u64());
    if domain.is_empty() {
        return list(b).await;
    }
    match width {
        Some(0) => set_many(b, domain, true).await,
        Some(1) => set_many(b, domain, false).await,
        _ => Err(anyhow!(
            "adblock con dominio necesita width=0 (desactivar) o width=1 (restaurar)"
        )),
    }
}

/// Variante que no necesita un target adjunto: se llama antes de `attach`.
pub async fn run(a: &Value) -> Result<String> {
    let b = Browser::ensure().await?;
    dispatch(&b, a).await
}
