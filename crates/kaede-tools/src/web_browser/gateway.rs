//! Resolución de "protectores de enlaces": páginas que esconden la URL real
//! detrás de anuncios, countdowns y botones que no navegan hasta que se
//! cumplen ciertos clicks.
//!
//! La estrategia no es bloquear nada (eso rompe la página y el gateway no
//! entrega el enlace): es **instrumentar** la página antes de que corra su
//! propio JS, para que cuando por fin decida entregar el destino, nosotros ya
//! estemos escuchando. Se enganchan las cuatro vías por las que un gateway
//! entrega el enlace:
//!
//! 1. `window.open(...)` — el patrón más común (popup con form POST).
//! 2. `fetch` / `XMLHttpRequest` — el gateway pide el destino a su API.
//! 3. `HTMLFormElement.submit()` — POST a un dominio "ext".
//! 4. Navegación del frame — capturada por CDP (`Page.frameNavigated`).
//!
//! El hook se instala con `Page.addScriptToEvaluateOnNewDocument`, así que
//! sobrevive a los redirects y a los `document.write` del popup.

use anyhow::{Result, anyhow};
use serde_json::{Value, json};

use super::cdp::Cdp;

/// JS que se instala antes que cualquier script de la página.
///
/// Todo lo capturado va a `window.__kaede_gw`, que sobrevive porque el hook se
/// reinstala en cada documento nuevo.
const HOOK: &str = r##"(() => {
  if (window.__kaede_gw) return;
  const G = window.__kaede_gw = { opens: [], fetches: [], xhrs: [], forms: [], navs: [], writes: [] };
  const abs = (u) => { try { return new URL(String(u), location.href).href; } catch (e) { return String(u); } };
  const clip = (s, n) => { try { return String(s).slice(0, n); } catch (e) { return null; } };

  const ow = window.open;
  window.open = function (u, n, f) {
    G.opens.push({ url: u ? abs(u) : null, name: n || null });
    let w = null;
    try { w = ow.call(window, u, n, f); } catch (e) { G.opens.push({ error: String(e) }); }
    if (w) {
      try {
        const dw = w.document.write.bind(w.document);
        w.document.write = function (h) { G.writes.push(clip(h, 3000)); return dw(h); };
      } catch (e) {}
      try {
        const set = Object.getOwnPropertyDescriptor(w.Document.prototype, 'body');
        void set;
      } catch (e) {}
    }
    return w;
  };

  const of = window.fetch;
  if (of) {
    window.fetch = function (u, o) {
      const target = abs(u && u.url ? u.url : u);
      G.fetches.push({
        url: target,
        method: (o && o.method) || 'GET',
        body: o && o.body ? clip(o.body, 2000) : null
      });
      // Los detectores de adblock prueban a pedir un recurso de una red de
      // anuncios: si el bloqueador lo corta, la peticion falla y la pagina
      // concluye "tienes adblock" y no entrega el enlace. Se responde 200 con
      // un cuerpo vacio SOLO a esas sondas, para que el detector vea una red
      // normal. No se bloquea nada ni se altera el resto del trafico.
      if (isAdProbe(target)) {
        // El detector es un honeypot invertido: da por bueno el navegador
        // cuando la sonda responde como una peticion no-cors real, es decir
        // `type: 'opaque'` con `status: 0`. Un 200 normal lo delata como
        // bloqueador, asi que se devuelve un objeto con esa forma exacta.
        const opaque = {
          ok: false,
          status: 0,
          statusText: '',
          type: 'opaque',
          url: target,
          redirected: false,
          body: null,
          bodyUsed: false,
          headers: new Headers(),
          clone() { return this; },
          text: () => Promise.resolve(''),
          json: () => Promise.resolve({}),
          arrayBuffer: () => Promise.resolve(new ArrayBuffer(0)),
        };
        return Promise.resolve(opaque);
      }
      return of.apply(this, arguments);
    };
  }

  // Nombres de red de anuncios que usan los detectores como sonda. Es una
  // lista de patrones de red publicitaria, no de sitios: cualquier gateway de
  // cualquier web hace la misma prueba.
  const AD_PROBE = [
    'googlesyndication', 'doubleclick', 'googleadservices', 'adservice.google',
    'adsystem', 'adnxs', 'criteo', 'taboola', 'outbrain', 'pubmatic',
    'rubiconproject', 'openx', 'smartadserver', 'adform', 'casalemedia',
    'moatads', 'scorecardresearch', 'quantserve', 'amazon-adsystem',
    // Rutas de anuncio dentro de dominios grandes: los detectores las usan
    // porque un bloqueador las corta aunque el dominio sea "normal".
    '/pagead/', '/ads/', '/adserver/', '/adframe', '/adunit', '/banner_ad'
  ];
  function isAdProbe(u) {
    const low = String(u).toLowerCase();
    return AD_PROBE.some((n) => low.includes(n));
  }

  const xo = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (m, u) {
    const rec = { method: m, url: abs(u) };
    G.xhrs.push(rec);
    this.addEventListener('load', () => {
      try { rec.resp = clip(this.responseText, 1500); } catch (e) {}
    });
    return xo.apply(this, arguments);
  };
  const xs = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send = function (b) {
    if (b) G.xhrs.push({ body: clip(b, 2000) });
    return xs.apply(this, arguments);
  };

  const fs = HTMLFormElement.prototype.submit;
  HTMLFormElement.prototype.submit = function () {
    const body = {};
    try {
      for (const [k, v] of new FormData(this).entries()) body[k] = clip(v, 500);
    } catch (e) {}
    G.forms.push({ action: abs(this.action), method: this.method, body });
    return fs.apply(this, arguments);
  };

  window.addEventListener('beforeunload', () => { G.navs.push(location.href); });
})();"##;

/// Elige una pestana ya viva para trabajar.
///
/// Crear un target nuevo (`/json/new` o `Target.createTarget`) devuelve el
/// socket antes de que el renderer exista: en Vivaldi ese target puede no
/// contestar nunca a CDP, y el gateway se queda esperando un `Page.enable` que
/// jamas llega. Una pestana que ya esta cargada responde al instante, asi que
/// se reutiliza una y se navega en ella. Es ademas lo que hace un humano: el
/// protector se abre en una pestana normal, no en una recien nacida.
pub async fn pick_tab(
    b: &super::browser::Browser,
    want: Option<&str>,
) -> Result<super::browser::Target> {
    let mut pages = b.targets().await?;
    // Un fragmento explicito manda: el llamador sabe en que pestana esta el
    // sitio que publico el enlace, y de ahi debe salir el Referer.
    if let Some(w) = want.filter(|w| !w.trim().is_empty()) {
        let w = w.trim().to_lowercase();
        if let Some(i) = pages
            .iter()
            .position(|t| t.id.to_lowercase().contains(&w) || t.url.to_lowercase().contains(&w))
        {
            return Ok(pages.swap_remove(i));
        }
    }
    let mut fallback: Option<super::browser::Target> = None;
    for t in pages {
        if !t.url.starts_with("http") {
            continue;
        }
        // Preferir una pestana que no sea el propio gateway: machacar la
        // pestana del usuario con anuncios es peor que reutilizar una
        // cualquiera. Se decide por la forma de la URL, no por el dominio.
        if !looks_like_gateway(&t.url) {
            return Ok(t);
        }
        if fallback.is_none() {
            fallback = Some(t);
        }
    }
    fallback.ok_or_else(|| anyhow!("no live http tab to reuse; open any page in the browser first"))
}

/// Heuristica de "esta URL es un salto/redirector", sin conocer el dominio.
///
/// Un protector de enlaces se reconoce por su forma: ruta de salto corta
/// (`/l.php`, `/go/`, `/out/`, `/redirect`, `/link`, `/away`) o un parametro
/// cuyo valor es un token largo en base64/hex. Sirve para cualquier sitio.
fn looks_like_gateway(url: &str) -> bool {
    let low = url.to_lowercase();
    let path = low.split(['?', '#']).next().unwrap_or(&low);
    const HOP: &[&str] = &[
        "/l.php", "/go/", "/out/", "/out.php", "/redirect", "/redir", "/link/", "/links/",
        "/away", "/visit", "/click", "/jump", "/gateway", "/protect", "/safe/", "/url?",
    ];
    if HOP.iter().any(|h| path.contains(h)) {
        return true;
    }
    if let Some((_, q)) = low.split_once('?') {
        for pair in q.split('&') {
            if let Some((_, v)) = pair.split_once('=') {
                if v.len() >= 60 && !v.contains('/') && !v.contains('.') {
                    return true;
                }
            }
        }
    }
    false
}

/// Instala el hook en el target actual (y en cada documento futuro).
pub async fn install(cdp: &Cdp) -> Result<()> {
    // `Page.addScriptToEvaluateOnNewDocument` solo responde con el dominio Page
    // habilitado, y en un target recien creado el enable puede tardar. Se espera
    // con presupuesto corto en vez de lanzarlo y cruzar los dedos: sin esto el
    // hook se perdia en la carrera y el gateway entregaba el enlace sin que
    // nadie escuchara.
    cdp.call_within("Page.enable", json!({}), std::time::Duration::from_secs(5))
        .await
        .ok();
    cdp.call_within(
        "Page.addScriptToEvaluateOnNewDocument",
        json!({"source": HOOK}),
        std::time::Duration::from_secs(8),
    )
    .await?;
    // Y en el documento que ya está cargado, para no perder los clicks que
    // ocurran antes del siguiente redirect.
    cdp.eval(HOOK).await.ok();
    Ok(())
}

/// Devuelve el log acumulado por el hook.
pub async fn log(cdp: &Cdp) -> Result<Value> {
    let v = cdp
        .eval("JSON.stringify(window.__kaede_gw || null)")
        .await?;
    match v {
        Value::String(s) if !s.is_empty() && s != "null" => {
            Ok(serde_json::from_str(&s).unwrap_or(Value::Null))
        }
        _ => Ok(Value::Null),
    }
}

/// Busca en el log la primera URL que parezca el destino real.
///
/// Se descartan las que apuntan al propio gateway o a redes de anuncios: el
/// objetivo es el enlace de descarga, no el siguiente anuncio.
pub fn real_target(log: &Value) -> Option<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |u: &str| {
        if is_plausible_target(u) && !out.iter().any(|e| e == u) {
            out.push(u.to_string());
        }
    };
    for key in ["opens", "forms", "fetches"] {
        if let Some(arr) = log.get(key).and_then(Value::as_array) {
            for o in arr {
                let u = o
                    .get("url")
                    .or_else(|| o.get("action"))
                    .and_then(Value::as_str);
                if let Some(u) = u {
                    // Las sondas de adblock son peticiones HEAD a redes de
                    // anuncios: nunca son el destino, y tomarlas por tal deja
                    // al agente persiguiendo un anuncio.
                    let is_head = o.get("method").and_then(Value::as_str) == Some("HEAD");
                    if is_head || is_ad_probe(u) {
                        continue;
                    }
                    push(u);
                }
            }
        }
    }
    out.into_iter().next()
}

/// Redes de anuncios que los detectores usan como sonda.
///
/// Es la misma lista que el hook de JS: si una URL pertenece a una de estas
/// redes, es una prueba de adblock, no el enlace que el usuario pidio.
fn is_ad_probe(u: &str) -> bool {
    const AD_PROBE: &[&str] = &[
        "googlesyndication",
        "doubleclick",
        "googleadservices",
        "adservice.google",
        "adsystem",
        "adnxs",
        "criteo",
        "taboola",
        "outbrain",
        "pubmatic",
        "rubiconproject",
        "openx",
        "smartadserver",
        "adform",
        "casalemedia",
        "moatads",
        "scorecardresearch",
        "quantserve",
        "amazon-adsystem",
        "/pagead/",
        "/ads/",
        "/adserver/",
        "/adframe",
        "/adunit",
        "/banner_ad",
    ];
    let low = u.to_lowercase();
    AD_PROBE.iter().any(|n| low.contains(n))
}

/// Decide si una URL capturada puede ser el destino real.
///
/// Sin listas de dominios: se descarta el ruido por su forma, no por su
/// nombre. Cuenta como ruido un recurso estatico (imagen, fuente, css, js) y
/// una baliza de analitica (ruta con `/collect`, `/beacon`, `/ping`, `/log`,
/// `/gen_204`, `/rss`).
fn is_plausible_target(u: &str) -> bool {
    let low = u.to_lowercase();
    if !low.starts_with("http") {
        return false;
    }
    let path = low.split(['?', '#']).next().unwrap_or(&low);
    const STATIC_EXT: &[&str] = &[
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".css", ".js", ".woff",
        ".woff2", ".ttf", ".mp4", ".webm", ".json", ".xml", ".rss",
    ];
    if STATIC_EXT.iter().any(|e| path.ends_with(e)) {
        return false;
    }
    const BEACON: &[&str] = &[
        "/collect", "/beacon", "/ping", "/gen_204", "/log", "/analytics", "/track",
        "/telemetry", "/metrics", "/rss", "/feed",
    ];
    if BEACON.iter().any(|b| path.contains(b)) {
        return false;
    }
    true
}

/// Pulsa el botón más plausible de "continuar" y devuelve qué pulsó.
///
/// Los gateways rotulan el botón de mil maneras y a veces lo esconden tras un
/// `div` con `onclick`. Se busca por texto y, si no hay, por el primer
/// elemento clickeable grande que no sea un enlace de anuncio.
pub async fn click_continue(cdp: &Cdp) -> Result<String> {
    let js = r##"(() => {
  const words = ['continuar','continue','haz clic','click aqui','click aquí','clic aqui','clic aquí',
                 'descargar','download','ver enlace','obtener enlace','generar enlace','saltar',
                 'skip','ir al enlace','acceder','verificar','esperando','go','next','siguiente'];
  const cands = [...document.querySelectorAll('button,a,div[onclick],span[onclick],input[type=button],input[type=submit]')];
  const score = (el) => {
    const t = ((el.innerText || el.value || el.textContent || '') + ' ' + (el.id || '') + ' ' + (el.className || '')).toLowerCase();
    let s = 0;
    for (const w of words) if (t.includes(w)) s += 10;
    const r = el.getBoundingClientRect();
    if (r.width > 80 && r.height > 24) s += 3;
    if (el.disabled) s -= 50;
    if (r.width === 0 || r.height === 0) s -= 50;
    return s;
  };
  let best = null, bestScore = 0;
  for (const el of cands) {
    const s = score(el);
    if (s > bestScore) { bestScore = s; best = el; }
  }
  if (!best || bestScore < 10) return 'NO_BUTTON';
  const label = ((best.innerText || best.value || best.textContent || '') + '').replace(/\s+/g, ' ').trim().slice(0, 60);
  best.scrollIntoView({block: 'center'});
  best.click();
  return 'CLICKED:' + label;
})()"##;
    cdp.eval_str(js).await
}

/// Resuelve un gateway: navega, instrumenta, pulsa y devuelve el destino.
pub async fn resolve(
    cdp: &Cdp,
    url: &str,
    referer: Option<&str>,
    max_clicks: u32,
    wait_ms: u64,
) -> Result<String> {
    // El Referer se deduce solo: si el llamador no lo da, se usa el origen de
    // la pestana reutilizada (que es de donde el usuario venia) y, si tampoco
    // hay, el origen del propio gateway. Asi la tool no necesita que nadie le
    // diga "manda este referer" para cada sitio.
    // OJO: se lee ANTES de navegar. Despues, `location.origin` ya es el del
    // propio gateway y el header no sirve de nada.
    let referer = match referer {
        Some(r) if !r.is_empty() => Some(r.to_string()),
        _ => cdp
            .eval_str("document.referrer || (location.origin + '/')")
            .await
            .ok()
            .filter(|r| r.starts_with("http") && !r.is_empty()),
    };
    if let Some(r) = referer {
        cdp.call(
            "Network.setExtraHTTPHeaders",
            json!({"headers": {"Referer": r}}),
        )
        .await
        .ok();
    }
    cdp.fire("Runtime.enable", json!({})).ok();
    install(cdp).await?;
    // Muchos protectores solo entregan el enlace si la peticion trae el
    // Referer del sitio que lo publico; sin el devuelven una pagina vacia o
    // redirigen a un anuncio. Se fija a nivel de red para que valga tambien
    // para los redirects y los POST del popup.
    cdp.call("Page.navigate", json!({"url": url})).await?;
    super::page::settle(cdp, 12000).await.ok();

    let mut trail: Vec<String> = Vec::new();
    let mut found: Option<String> = None;

    for round in 0..max_clicks {
        if let Ok(l) = log(cdp).await {
            if let Some(t) = real_target(&l) {
                found = Some(t);
                break;
            }
        }
        let clicked = click_continue(cdp).await.unwrap_or_default();
        trail.push(format!("round {round}: {clicked}"));
        if clicked == "NO_BUTTON" {
            // Sin botón: puede que el gateway ya haya entregado el enlace por
            // API, o que esté esperando un countdown. Se espera y se reintenta.
            tokio::time::sleep(std::time::Duration::from_millis(wait_ms)).await;
            if let Ok(l) = log(cdp).await {
                if let Some(t) = real_target(&l) {
                    found = Some(t);
                    break;
                }
            }
            continue;
        }
        tokio::time::sleep(std::time::Duration::from_millis(wait_ms)).await;
    }

    let final_url = cdp.eval_str("location.href").await.unwrap_or_default();
    let l = log(cdp).await.unwrap_or(Value::Null);

    let mut out = String::new();
    out.push_str(&format!("gateway: {url}\n"));
    out.push_str(&format!("final page: {final_url}\n"));
    match &found {
        Some(t) => out.push_str(&format!("REAL TARGET: {t}\n")),
        None => out.push_str("REAL TARGET: (not found)\n"),
    }
    if !trail.is_empty() {
        out.push_str("\nclicks:\n");
        for t in &trail {
            out.push_str(&format!("  {t}\n"));
        }
    }
    if let Some(opens) = l.get("opens").and_then(Value::as_array) {
        if !opens.is_empty() {
            out.push_str("\nwindow.open:\n");
            for o in opens.iter().take(8) {
                out.push_str(&format!("  {}\n", o));
            }
        }
    }
    if let Some(forms) = l.get("forms").and_then(Value::as_array) {
        if !forms.is_empty() {
            out.push_str("\nform submits:\n");
            for o in forms.iter().take(8) {
                out.push_str(&format!("  {}\n", o));
            }
        }
    }
    if let Some(f) = l.get("fetches").and_then(Value::as_array) {
        if !f.is_empty() {
            out.push_str("\nfetch:\n");
            for o in f.iter().take(8) {
                out.push_str(&format!("  {}\n", o));
            }
        }
    }
    if let Some(x) = l.get("xhrs").and_then(Value::as_array) {
        if !x.is_empty() {
            out.push_str("\nxhr:\n");
            for o in x.iter().take(8) {
                out.push_str(&format!("  {}\n", o));
            }
        }
    }
    if found.is_none() {
        return Err(anyhow!("{out}"));
    }
    Ok(out)
}
