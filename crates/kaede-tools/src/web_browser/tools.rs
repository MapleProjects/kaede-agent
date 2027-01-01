//! Las tres tools nativas del navegador: `see`, `act` y `web`.
//!
//! Portadas de `kaede-web-tools` (antes un servidor MCP) a este crate. La
//! lógica es la misma; lo único que cambia es que los argumentos llegan como
//! `serde_json::Value` en vez de por el router de rmcp.

use anyhow::{Result, anyhow};
use serde_json::{Value, json};

use super::browser::{self, Browser};
use super::cdp::Cdp;
use super::{page, shot};

// ------------------------------------------------------------- definiciones

pub fn tool_definitions() -> Vec<(&'static str, &'static str, Value)> {
    vec![
        (
            "see",
            "Current page as a compact numbered list of controls. \
             Refs look like #7 and stay valid for the next act() call. \
             image=true writes a PNG and returns its path; text=true adds the readable text; \
             full_page=true captures the whole document. \
             Rows carry the state that changes a decision (on/off, value, disabled), so one \
             call is usually enough to know what to press.",
            json!({
                "type": "object",
                "properties": {
                    "image": { "type": "boolean", "description": "Take a PNG of the page and return its path." },
                    "text": { "type": "boolean", "description": "Also return the readable text of the page, top to bottom." },
                    "full_page": { "type": "boolean", "description": "Capture the whole page instead of the visible viewport." },
                    "tab": { "type": "string", "description": "Tab id or a fragment of its URL/title. Defaults to the active page." }
                }
            }),
        ),
        (
            "act",
            "Do one thing on the page and return the resulting page. \
             action: open | goto | click | type | fill | press | scroll | hover | select | \
             check | uncheck | back | forward | reload | wait | close | upload | submit. \
             target: '#7' | 'text=Sign in' | 'css=.btn' | 'x,y'. \
             text: what to type, the option to select, or the URL for open/goto. \
             key: enter/tab/escape/backspace/arrows for press. \
             direction+amount for scroll. timeout in ms for wait. \
             image=true also returns a screenshot of the result.",
            json!({
                "type": "object",
                "properties": {
                    "action": { "type": "string", "description": "open | goto | click | type | fill | press | scroll | hover | select | check | uncheck | back | forward | reload | wait | close | upload | submit" },
                    "target": { "type": "string", "description": "'#7' | 'text=Sign in' | 'css=.btn' | 'x,y'. Refs come from see()." },
                    "text": { "type": "string", "description": "Text for type/fill, option label for select, URL for open/goto." },
                    "key": { "type": "string", "description": "Key for press: enter, tab, escape, backspace, up/down/left/right, space." },
                    "direction": { "type": "string", "description": "Scroll direction: down, up, left, right, top, bottom." },
                    "amount": { "type": "integer", "description": "Pixels to scroll. Defaults to one viewport." },
                    "timeout": { "type": "integer", "description": "Milliseconds to wait for action=wait. Defaults to 2000." },
                    "tab": { "type": "string", "description": "Tab id or URL/title fragment. Defaults to the active page." },
                    "image": { "type": "boolean", "description": "Return a screenshot of the result too." }
                },
                "required": ["action"]
            }),
        ),
        (
            "web",
            "Everything that is not reading or pressing: \
             use (switch the browser: vivaldi | chrome | brave | edge | chromium — the \
             choice sticks for every later call, so it is made once, not repeated), \
             tabs (list open pages), cookies (read the session), storage (localStorage), \
             eval (run JavaScript and get the value), html (outerHTML of a selector), \
             links (every href on the page), forms (fields and their labels), \
             download (save a URL to disk), history (back/forward stack), \
             viewport (set width/height), useragent (set the UA), dialog (accept/dismiss \
             a native dialog), frame (list iframes), \
             shot (capture the page to a PNG without touching the window: full=true for the \
             whole document, text=<selector> to clip one element, width to scale it), \
             adblock (read or change the browser's own ad blocker for a domain: \
             text=<domain> with width=0 disables it, width=1 restores the default; \
             no text lists the current per-site exceptions), \
             gateway (resolve an ad/link-protector page: hooks window.open, fetch, \
             XHR and form.submit before the page runs, clicks the continue button \
             until the real destination appears, and returns it). \
             Use it to get data out of a page without clicking through it.",
            json!({
                "type": "object",
                "properties": {
                    "action": {"type":"string","description":"tabs | cookies | storage | eval | html | links | forms | download | history | viewport | useragent | dialog | frame | gateway | shot | adblock | use"},
                    "tab": { "type": "string", "description": "Tab id or URL/title fragment for tabs/close." },
                    "text": {"type":"string","description":"JavaScript for eval, selector for html/links/forms/shot, path for download, browser name for use, URL for gateway, domain for adblock."},
                    "target": {"type":"string","description":"For gateway: optional Referer to send (the page that published the link). Omit to derive it automatically."},
                    "width": {"type":"integer","description":"Width for viewport or shot; for gateway, max continue-clicks (default 6); for adblock, 0 disables the blocker for the domain and 1 restores the default."},
                    "height": {"type":"integer","description":"Height for viewport; for gateway, ms to wait between clicks (default 2500)."},
                    "full": {"type":"boolean","description":"For shot: capture the whole document instead of the viewport."}
                },
                "required": ["action"]
            }),
        ),
    ]
}

pub const WEB_TOOLS: &[&str] = &["see", "act", "web"];

pub fn is_web_tool(name: &str) -> bool {
    WEB_TOOLS.contains(&name)
}

// ------------------------------------------------------------------ helpers

async fn attach(tab: Option<&str>) -> Result<(Browser, Cdp, String)> {
    let b = Browser::ensure().await?;
    let (t, c) = b.attach(tab).await?;
    let label = format!(
        "{} {} {}",
        b.kind.name(),
        &t.id[..t.id.len().min(8)],
        short_url(if t.url.is_empty() { "about:blank" } else { &t.url })
    );
    Ok((b, c, label))
}

/// Shorten a URL for the header.
///
/// OAuth and SSO redirects carry query strings of several thousand characters.
/// Printing one of those in full costs more tokens than the whole snapshot.
fn short_url(url: &str) -> String {
    let base = url.split(['?', '#']).next().unwrap_or(url);
    if base.chars().count() <= 90 {
        base.to_string()
    } else {
        let head: String = base.chars().take(60).collect();
        let tail: String = base
            .chars()
            .rev()
            .take(24)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        format!("{head}…{tail}")
    }
}

async fn header(cdp: &Cdp) -> String {
    let js = "location.href + '\\u0001' + document.title + '\\u0001' + \
              (document.readyState || '')";
    match cdp.eval_str(js).await {
        Ok(s) => {
            let mut it = s.split('\u{1}');
            let url = short_url(it.next().unwrap_or(""));
            let title: String = it.next().unwrap_or("").chars().take(80).collect();
            let state = it.next().unwrap_or("").to_string();
            format!("page={url} title={title:?} state={state}")
        }
        Err(e) => format!("page=? ({e})"),
    }
}

async fn complaints(cdp: &Cdp) -> String {
    let ev = cdp.drain_events().await;
    if ev.is_empty() {
        return String::new();
    }
    let mut out = String::from("\npage reported:\n");
    for e in ev.iter().take(4) {
        let short: String = e.chars().take(220).collect();
        out.push_str(&format!("  {short}\n"));
    }
    out
}

fn normalise_url(raw: &str) -> String {
    let t = raw.trim();
    if t.starts_with("http://") || t.starts_with("https://") || t.starts_with("file://") {
        return t.to_string();
    }
    if t.contains('.') && !t.contains(' ') {
        return format!("https://{t}");
    }
    format!("https://www.google.com/search?q={}", urlencode(t))
}

fn urlencode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            b' ' => "+".to_string(),
            other => format!("%{other:02X}"),
        })
        .collect()
}

fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

fn opt_bool(args: &Value, key: &str) -> bool {
    args.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn opt_u64(args: &Value, key: &str) -> Option<u64> {
    args.get(key).and_then(Value::as_u64)
}

fn opt_i64(args: &Value, key: &str) -> Option<i64> {
    args.get(key).and_then(Value::as_i64)
}

// ------------------------------------------------------------------ despacho

pub async fn call(tool: &str, args: &Value) -> Result<String> {
    match tool {
        "see" => see(args).await,
        "act" => act(args).await,
        "web" => web(args).await,
        other => Err(anyhow!("tool de navegador desconocida: {other}")),
    }
}

async fn see(a: &Value) -> Result<String> {
    let (_b, cdp, label) = attach(opt_str(a, "tab")).await?;
    let mut out = format!("{label}\n{}\n", header(&cdp).await);
    if opt_bool(a, "text") {
        out.push_str(&page::text(&cdp).await?);
        out.push('\n');
    } else {
        out.push_str(&page::snapshot(&cdp, false).await?);
    }
    if opt_bool(a, "image") {
        let path = shot::shot_path("see");
        let info = shot::capture(&cdp, &path, opt_bool(a, "full_page"), shot::SHOT_WIDTH).await?;
        out.push_str(&format!("\n[screenshot: {info}]"));
    }
    out.push_str(&complaints(&cdp).await);
    Ok(out)
}

async fn act(a: &Value) -> Result<String> {
    let action = opt_str(a, "action")
        .unwrap_or("")
        .trim()
        .to_lowercase();
    let target = opt_str(a, "target").unwrap_or("").trim().to_string();
    let want_image = opt_bool(a, "image");

    // Navigation and tab actions do not need a page attached first.
    match action.as_str() {
        "open" => {
            let url = opt_str(a, "text")
                .or_else(|| opt_str(a, "target"))
                .ok_or_else(|| anyhow!("open needs text=<url>"))?;
            let b = Browser::ensure().await?;
            let url = normalise_url(url);
            let t = b.open("about:blank").await?;
            let cdp = Cdp::connect(&t.ws).await?;
            // A target created a moment ago can answer these seconds late or
            // never, and their results are never read: they only turn on the
            // event streams. Awaiting them put hundreds of milliseconds in front
            // of every navigation, so they are fired and forgotten and the
            // navigation goes first.
            cdp.fire("Page.enable", json!({})).ok();
            cdp.fire("Runtime.enable", json!({})).ok();
            // `/json/new?<url>` is unreliable across Chrome builds: some
            // create the tab and drop the URL. Navigating explicitly is one
            // extra call and always lands.
            cdp.call("Page.navigate", json!({"url": url})).await?;
            page::settle(&cdp, 12000).await.ok();
            let mut out = format!("opened {}\n{}\n", t.id, header(&cdp).await);
            out.push_str(&page::snapshot(&cdp, false).await?);
            if want_image {
                let path = shot::shot_path("open");
                let info = shot::capture(&cdp, &path, false, shot::SHOT_WIDTH).await?;
                out.push_str(&format!("\n[screenshot: {info}]"));
            }
            return Ok(out);
        }
        "close" => {
            let b = Browser::ensure().await?;
            let t = b.pick(opt_str(a, "tab").or(Some(&target))).await?;
            b.close(&t.id).await?;
            let left = b.targets().await?;
            return Ok(format!(
                "closed {}\nopen pages: {}",
                t.id,
                left.iter()
                    .map(|t| format!("{} {}", t.id, t.url))
                    .collect::<Vec<_>>()
                    .join(" | ")
            ));
        }
        _ => {}
    }

    let (_b, cdp, label) = attach(opt_str(a, "tab")).await?;
    let note: String;

    match action.as_str() {
        "goto" => {
            let url = opt_str(a, "text")
                .or_else(|| opt_str(a, "target"))
                .ok_or_else(|| anyhow!("goto needs text=<url>"))?;
            let url = normalise_url(url);
            cdp.call("Page.navigate", json!({"url": url})).await?;
            note = format!("navigated to {url}");
            page::settle(&cdp, 10000).await.ok();
        }
        "click" | "submit" => {
            if target.is_empty() {
                return Err(anyhow!("click needs target=#N or text=..."));
            }
            note = page::click(&cdp, &target).await?;
            page::settle(&cdp, 4000).await.ok();
        }
        "type" => {
            let txt = opt_str(a, "text").ok_or_else(|| anyhow!("type needs text="))?;
            if !target.is_empty() {
                page::click(&cdp, &target).await?;
            }
            note = page::type_text(&cdp, txt).await?;
        }
        "fill" => {
            let txt = opt_str(a, "text").ok_or_else(|| anyhow!("fill needs text="))?;
            if target.is_empty() {
                return Err(anyhow!("fill needs target=#N or text=..."));
            }
            note = page::fill(&cdp, &target, txt).await?;
        }
        "press" => {
            let k = opt_str(a, "key").unwrap_or("enter");
            note = page::press(&cdp, k).await?;
            page::settle(&cdp, 4000).await.ok();
        }
        "scroll" => {
            let dir = opt_str(a, "direction").unwrap_or("down");
            let amount = opt_i64(a, "amount").unwrap_or_else(|| {
                if dir == "top" || dir == "bottom" {
                    0
                } else {
                    700
                }
            });
            note = page::scroll(&cdp, dir, amount).await?;
        }
        "hover" => {
            if target.is_empty() {
                return Err(anyhow!("hover needs target="));
            }
            let expr = page::resolve_public(&target)?;
            let (x, y, what) = page::centre_public(&cdp, &expr).await?;
            cdp.call(
                "Input.dispatchMouseEvent",
                json!({"type": "mouseMoved", "x": x, "y": y}),
            )
            .await?;
            note = format!("hovering {what}");
        }
        "select" => {
            let want = opt_str(a, "text").ok_or_else(|| anyhow!("select needs text="))?;
            if target.is_empty() {
                return Err(anyhow!("select needs target="));
            }
            let expr = page::resolve_public(&target)?;
            let payload = serde_json::to_string(want)?;
            let js = format!(
                r##"(() => {{
  const el = {expr};
  if (!el) return 'no-match';
  if (el.tagName !== 'SELECT') return 'not-a-select:' + el.tagName;
  const want = {payload}.toLowerCase();
  const opt = Array.from(el.options).find(o => o.text.trim().toLowerCase().includes(want) || o.value.toLowerCase() === want);
  if (!opt) return 'no-option:' + Array.from(el.options).map(o => o.text.trim()).join('|');
  el.value = opt.value;
  el.dispatchEvent(new Event('input', {{bubbles: true}}));
  el.dispatchEvent(new Event('change', {{bubbles: true}}));
  return 'selected:' + opt.text.trim();
}})()"##
            );
            let r = cdp.eval_str(&js).await?;
            if r.starts_with("no-match")
                || r.starts_with("not-a-select")
                || r.starts_with("no-option")
            {
                return Err(anyhow!("{r}"));
            }
            note = r;
        }
        "check" | "uncheck" => {
            if target.is_empty() {
                return Err(anyhow!("{action} needs target="));
            }
            note = page::set_checked(&cdp, &target, action == "check").await?;
        }
        "back" | "forward" => {
            let delta = if action == "back" { -1 } else { 1 };
            cdp.eval(&format!("history.go({delta}); true")).await?;
            page::settle(&cdp, 8000).await.ok();
            note = format!("history.go({delta})");
        }
        "reload" => {
            cdp.call("Page.reload", json!({"ignoreCache": false})).await?;
            page::settle(&cdp, 10000).await.ok();
            note = "reloaded".into();
        }
        "wait" => {
            let ms = opt_u64(a, "timeout").unwrap_or(2000).min(30_000);
            note = page::settle(&cdp, ms).await?;
        }
        "upload" => {
            let path = opt_str(a, "text").ok_or_else(|| anyhow!("upload needs text=<path>"))?;
            if target.is_empty() {
                return Err(anyhow!("upload needs target= the file input"));
            }
            let expr = page::resolve_public(&target)?;
            let js = format!(
                "(() => {{ const el = {expr}; if (!el) return 'no-match'; \
                 el.setAttribute('data-kaede-upload', '1'); return 'ok'; }})()"
            );
            if cdp.eval_str(&js).await? != "ok" {
                return Err(anyhow!("nothing matches that target"));
            }
            let doc = cdp.call("DOM.getDocument", json!({"depth": -1})).await?;
            let root = doc
                .get("root")
                .and_then(|r| r.get("nodeId"))
                .and_then(|n| n.as_u64())
                .ok_or_else(|| anyhow!("cannot read the DOM tree"))?;
            let q = cdp
                .call(
                    "DOM.querySelector",
                    json!({"nodeId": root, "selector": "[data-kaede-upload=\"1\"]"}),
                )
                .await?;
            let node = q.get("nodeId").and_then(|n| n.as_u64()).unwrap_or(0);
            if node == 0 {
                return Err(anyhow!("the file input is not in the DOM tree"));
            }
            cdp.call(
                "DOM.setFileInputFiles",
                json!({"nodeId": node, "files": [path]}),
            )
            .await?;
            note = format!("uploaded {path}");
        }
        other => return Err(anyhow!("unknown action {other:?}")),
    }

    let mut out = format!("{label}\n{}\n{note}\n", header(&cdp).await);
    out.push_str(&page::snapshot(&cdp, false).await?);
    if want_image {
        let path = shot::shot_path("act");
        let info = shot::capture(&cdp, &path, false, shot::SHOT_WIDTH).await?;
        out.push_str(&format!("\n[screenshot: {info}]"));
    }
    out.push_str(&complaints(&cdp).await);
    Ok(out)
}

async fn web(a: &Value) -> Result<String> {
    let action = opt_str(a, "action").unwrap_or("").trim().to_lowercase();

    match action.as_str() {
        "use" => {
            let want = opt_str(a, "text").ok_or_else(|| anyhow!("use needs text=<browser>"))?;
            let kind = browser::Kind::parse(want).ok_or_else(|| {
                anyhow!(
                    "unknown browser {want:?}; pick one of: {}",
                    browser::Kind::all()
                        .iter()
                        .map(|k| k.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
            // El orden importa: primero se comprueba que el navegador existe y
            // arranca, y solo despues se persiste la eleccion. Al reves, pedir
            // un navegador no instalado dejaba el estado pegajoso apuntando a
            // el y todas las llamadas siguientes fallaban hasta borrar el
            // fichero a mano.
            let b = Browser::ensure_kind(kind).await?;
            browser::select(kind)?;
            let pages = b.targets().await.unwrap_or_default();
            let mut out = format!(
                "browser is now {} (port {}, {} profile) — every later call uses it\n",
                kind.name(),
                b.port,
                if kind.is_personal() {
                    "personal"
                } else {
                    "private"
                }
            );
            out.push_str(&format!("{} page(s) open\n", pages.len()));
            for t in pages.iter().take(10) {
                out.push_str(&format!("{} {}\n  {}\n", t.id, t.title, t.url));
            }
            return Ok(out);
        }
        "tabs" => {
            let b = Browser::ensure().await?;
            let pages = b.targets().await?;
            if pages.is_empty() {
                return Ok(format!("no open pages in {}", b.kind.name()));
            }
            let mut out = format!(
                "{} page(s) in {} on port {}\n",
                pages.len(),
                b.kind.name(),
                b.port
            );
            for t in pages {
                out.push_str(&format!("{} {}\n  {}\n", t.id, t.title, t.url));
            }
            return Ok(out);
        }
        "gateway" => {
            // Resolver un protector de enlaces no necesita un target ya
            // adjunto: se abre uno propio para no ensuciar la pestana del
            // usuario con los anuncios del gateway.
            let url = opt_str(a, "text")
                .ok_or_else(|| anyhow!("gateway needs text=<url del protector>"))?;
            let clicks = opt_u64(a, "width").unwrap_or(6) as u32;
            let wait = opt_u64(a, "height").unwrap_or(2500);
            let b = Browser::ensure().await?;
            // `tab` elige la pestana concreta: la que esta en el sitio que
            // publico el enlace, de donde sale el Referer correcto.
            let t = super::gateway::pick_tab(&b, opt_str(a, "tab").as_deref()).await?;
            let cdp = Cdp::connect(&t.ws).await?;
            // `target` lleva el Referer: los protectores suelen exigir el del
            // sitio que publico el enlace y sin el devuelven una pagina vacia.
            let referer = opt_str(a, "target");
            let out =
                super::gateway::resolve(&cdp, &url, referer.as_deref(), clicks, wait).await?;
            return Ok(format!("{} {}\n{out}", b.kind.name(), &t.id[..t.id.len().min(8)]));
        }
        "adblock" => {
            // El bloqueador integrado de Vivaldi no vive en la pestana: su API
            // solo existe en la pagina de UI del navegador, asi que esto no
            // necesita (ni debe) adjuntarse a la pestana del usuario.
            return super::adblock::run(a).await;
        }
        "shot" => {
            // Captura sin tocar la ventana: no la enfoca, no la redimensiona y
            // no cambia el espacio de trabajo activo. `full` mide el documento
            // y crece el viewport solo para el pintado, restaurandolo despues.
            let (_b, cdp, label) = attach(opt_str(a, "tab")).await?;
            let path = shot::shot_path("shot");
            let width = opt_u64(a, "width").unwrap_or(shot::SHOT_WIDTH as u64) as u32;
            let info = match opt_str(a, "text").filter(|s| !s.trim().is_empty()) {
                Some(sel) => shot::capture_el(&cdp, &path, sel, width).await?,
                None => shot::capture(&cdp, &path, opt_bool(a, "full"), width).await?,
            };
            return Ok(format!("{label}\n[screenshot: {info}]"));
        }
        "download" => {
            use std::io::Write;
            const MAX_DOWNLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
            let url = opt_str(a, "text").ok_or_else(|| anyhow!("download needs text=<url>"))?;
            let filename = safe_download_filename(url);
            let dest = std::env::temp_dir().join(filename);
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(120))
                .build()?;
            let mut resp = client.get(url).send().await?;
            let status = resp.status();
            if !status.is_success() {
                return Err(anyhow!("download failed with HTTP {status} for {url}"));
            }
            if let Some(len) = resp.content_length()
                && len > MAX_DOWNLOAD_BYTES
            {
                return Err(anyhow!(
                    "download size {len} bytes exceeds {} GiB safety cap",
                    MAX_DOWNLOAD_BYTES / (1024 * 1024 * 1024)
                ));
            }
            let file = std::fs::File::create(&dest)?;
            let mut writer = std::io::BufWriter::with_capacity(64 * 1024, file);
            let mut written = 0u64;
            while let Some(chunk) = resp.chunk().await? {
                written += chunk.len() as u64;
                if written > MAX_DOWNLOAD_BYTES {
                    drop(writer);
                    let _ = std::fs::remove_file(&dest);
                    return Err(anyhow!(
                        "download exceeded {} GiB safety cap",
                        MAX_DOWNLOAD_BYTES / (1024 * 1024 * 1024)
                    ));
                }
                if let Err(err) = writer.write_all(&chunk) {
                    drop(writer);
                    let _ = std::fs::remove_file(&dest);
                    return Err(err.into());
                }
            }
            writer.flush()?;
            return Ok(format!("saved {} ({} KB)", dest.display(), written / 1024));
        }
        _ => {}
    }

    let (_b, cdp, label) = attach(opt_str(a, "tab")).await?;
    let out = match action.as_str() {
        "cookies" => {
            let r = cdp.call("Network.getCookies", json!({})).await?;
            let arr = r
                .get("cookies")
                .and_then(|c| c.as_array())
                .cloned()
                .unwrap_or_default();
            if arr.is_empty() {
                "no cookies".to_string()
            } else {
                arr.iter()
                    .map(|c| {
                        format!(
                            "{}={} ({} {})",
                            c.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                            c.get("value").and_then(|v| v.as_str()).unwrap_or(""),
                            c.get("domain").and_then(|v| v.as_str()).unwrap_or(""),
                            if c.get("httpOnly").and_then(|v| v.as_bool()).unwrap_or(false) {
                                "httpOnly"
                            } else {
                                "js"
                            }
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            }
        }
        "storage" => {
            let js = r##"(() => {
  const out = [];
  for (let i = 0; i < localStorage.length && i < 60; i++) {
    const k = localStorage.key(i);
    out.push(k + '=' + (localStorage.getItem(k) || '').slice(0, 120));
  }
  return out.length ? out.join('\n') : 'localStorage is empty';
})()"##;
            cdp.eval_str(js).await?
        }
        "eval" => {
            let js = opt_str(a, "text").ok_or_else(|| anyhow!("eval needs text=<js>"))?;
            let v = cdp.eval(js).await?;
            match v {
                Value::String(s) => s,
                Value::Null => "(null)".into(),
                other => serde_json::to_string_pretty(&other)?,
            }
        }
        "html" => {
            let sel = opt_str(a, "text").unwrap_or("body");
            let sel_json = serde_json::to_string(sel)?;
            let js = format!(
                "(() => {{ const sel = {sel_json}; const el = document.querySelector(sel); \
                 return el ? el.outerHTML.slice(0, 20000) : 'no element matches ' + sel; }})()"
            );
            cdp.eval_str(&js).await?
        }
        "links" => {
            let js = r##"(() => {
  const seen = new Set();
  const out = [];
  for (const a of document.querySelectorAll('a[href]')) {
    const href = a.href;
    if (!href || seen.has(href)) continue;
    seen.add(href);
    const t = (a.innerText || a.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 70);
    out.push(t + ' -> ' + href);
    if (out.length >= 80) break;
  }
  return out.length ? out.join('\n') : 'no links on this page';
})()"##;
            cdp.eval_str(js).await?
        }
        "forms" => {
            let js = r##"(() => {
  const out = [];
  for (const f of document.querySelectorAll('form')) {
    out.push('form action=' + (f.action || '(none)') + ' method=' + (f.method || 'get'));
    for (const el of f.querySelectorAll('input,select,textarea,button')) {
      const lab = el.getAttribute('aria-label') || el.getAttribute('placeholder') ||
        (el.labels && el.labels[0] ? el.labels[0].innerText : '') || el.name || '';
      out.push('  ' + el.tagName.toLowerCase() + ' type=' + (el.type || '') +
        ' name=' + (el.name || '') + ' label=' + JSON.stringify(lab.trim().slice(0, 50)) +
        (el.required ? ' required' : ''));
    }
  }
  return out.length ? out.join('\n') : 'no forms on this page';
})()"##;
            cdp.eval_str(js).await?
        }
        "history" => {
            let js = "JSON.stringify({length: history.length, index: history.state ? 'has-state' : 'none'})";
            cdp.eval_str(js).await?
        }
        "viewport" => {
            // width=0 clears the override and goes back to the window's own size.
            if opt_u64(a, "width") == Some(0) {
                browser::clear_viewport();
                cdp.call("Emulation.clearDeviceMetricsOverride", json!({}))
                    .await?;
                "viewport override cleared".to_string()
            } else {
                let w = opt_u64(a, "width").unwrap_or(1440) as u32;
                let h = opt_u64(a, "height").unwrap_or(900) as u32;
                // Resize the real window first. Emulating a viewport taller
                // than the window makes Chrome paint the page again for every
                // slice that does not fit, so a capture comes back with the
                // same screen repeated four times.
                let mut resized = false;
                if let Ok(win) = cdp.call("Browser.getWindowForTarget", json!({})).await {
                    if let Some(id) = win.get("windowId").and_then(|v| v.as_i64()) {
                        if cdp
                            .call(
                                "Browser.setWindowBounds",
                                json!({"windowId": id,
                                       "bounds": {"width": w, "height": h,
                                                  "windowState": "normal"}}),
                            )
                            .await
                            .is_ok()
                        {
                            resized = true;
                        }
                    }
                }
                if resized {
                    browser::clear_viewport();
                    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                    format!("window resized to {w}x{h}")
                } else {
                    cdp.call(
                        "Emulation.setDeviceMetricsOverride",
                        json!({"width": w, "height": h, "deviceScaleFactor": 1, "mobile": false}),
                    )
                    .await?;
                    browser::save_viewport(w, h)?;
                    format!(
                        "viewport emulated at {w}x{h} (kept for later calls; width=0 clears it)"
                    )
                }
            }
        }
        "useragent" => {
            let ua = opt_str(a, "text").ok_or_else(|| anyhow!("useragent needs text="))?;
            cdp.call("Emulation.setUserAgentOverride", json!({"userAgent": ua}))
                .await?;
            format!("user agent set to {ua}")
        }
        "dialog" => {
            let accept = opt_str(a, "text").unwrap_or("accept") != "dismiss";
            cdp.call("Page.handleJavaScriptDialog", json!({"accept": accept}))
                .await?;
            format!("dialog {}", if accept { "accepted" } else { "dismissed" })
        }
        "frame" => {
            let js = r##"(() => {
  const out = [];
  for (const f of document.querySelectorAll('iframe')) {
    out.push((f.src || '(no src)') + (f.name ? ' name=' + f.name : ''));
  }
  return out.length ? out.join('\n') : 'no iframes on this page';
})()"##;
            let mut out = cdp.eval_str(js).await?;
            // A cross-origin frame is a separate CDP target: say which ones can
            // be driven, because those are the ones holding the card fields.
            if let Ok(list) = super::frames::foreign(&cdp).await {
                for f in list {
                    // The src of a tracking frame can be tens of kilobytes of
                    // percent-encoded bank URLs; the host and the name are what
                    // identify it.
                    let short: String = f.src.chars().take(120).collect();
                    out.push_str(&format!(
                        "\n  cross-origin: {} name={} (reachable as a CDP target)",
                        short, f.name
                    ));
                }
            }
            out
        }
        other => return Err(anyhow!("unknown action {other:?}")),
    };
    Ok(format!("{label}\n{}\n{out}", header(&cdp).await))
}

fn safe_download_filename(url: &str) -> String {
    let without_query = url.split(['?', '#']).next().unwrap_or(url);
    let raw_tail = without_query.rsplit('/').next().unwrap_or("");
    let cleaned: String = raw_tail
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('.');
    if trimmed.is_empty() {
        "download.bin".to_string()
    } else {
        trimmed.chars().take(120).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn web_tool_names_are_registered() {
        assert!(is_web_tool("see"));
        assert!(is_web_tool("act"));
        assert!(is_web_tool("web"));
        assert!(!is_web_tool("bash"));
    }

    #[test]
    fn tool_definitions_are_well_formed() {
        let defs = tool_definitions();
        assert_eq!(defs.len(), 3);
        for (name, desc, schema) in defs {
            assert!(!name.is_empty());
            assert!(desc.len() > 20, "{name} descripcion corta");
            assert!(schema.get("properties").is_some(), "{name} sin properties");
        }
    }

    #[test]
    fn urls_are_normalised() {
        assert_eq!(normalise_url("example.com"), "https://example.com");
        assert_eq!(normalise_url("https://a.b/c"), "https://a.b/c");
        assert!(normalise_url("hola mundo").starts_with("https://www.google.com/search?q="));
    }

    #[test]
    fn long_urls_are_shortened() {
        let long = format!("https://example.com/{}", "a".repeat(200));
        let s = short_url(&long);
        assert!(s.chars().count() < 100, "{s}");
        assert_eq!(short_url("https://a.b/c?token=xyz"), "https://a.b/c");
    }

    #[test]
    fn download_filenames_are_sanitized() {
        assert_eq!(
            safe_download_filename("https://example.com/files/cv.pdf?token=123#page=1"),
            "cv.pdf"
        );
        assert_eq!(safe_download_filename("https://example.com/.."), "download.bin");
        assert_eq!(safe_download_filename("https://example.com/"), "download.bin");
    }
}
