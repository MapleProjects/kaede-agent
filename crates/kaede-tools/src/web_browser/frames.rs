//! Cross-origin iframes (OOPIFs): the fields the DOM cannot reach.
//!
//! A payment widget (Worldpay, Stripe, Adyen), a captcha or an embedded login
//! lives in its own process. `iframe.contentDocument` throws, so the snapshot
//! used to print "cross-origin frames — not reachable from the DOM" and the
//! agent had no way to type into a card field that was plainly on screen.
//!
//! They are reachable: each one is a CDP target of type `iframe`, and
//! `Target.attachToTarget` with `flatten: true` hands back a session id that
//! makes `Runtime.evaluate` and `Input.insertText` work inside it. That is what
//! this module does, and it is the only reason `act(fill)` can fill a card
//! number.

use anyhow::{Result, anyhow};
use serde_json::{Value, json};

use super::cdp::Cdp;

/// A cross-origin iframe as seen from the page.
#[derive(Debug, Clone)]
pub struct Foreign {
    pub src: String,
    pub name: String,
    pub host: String,
}

/// An attached child target: the session id is what every call needs.
pub struct Attached {
    pub session: String,
    pub url: String,
    pub host: String,
    pub name: String,
}

/// List the iframes the DOM cannot read.
pub async fn foreign(cdp: &Cdp) -> Result<Vec<Foreign>> {
    let js = r##"(() => {
  const out = [];
  for (const f of document.querySelectorAll('iframe')) {
    let same = false;
    try { const d = f.contentDocument; same = !!(d && d.documentElement); } catch (e) { same = false; }
    if (same) continue;
    let host = '';
    try { host = new URL(f.src, location.href).host; } catch (e) {}
    out.push({src: f.src || '', name: f.name || '', host: host});
  }
  return out;
})()"##;
    let v = cdp.eval(js).await?;
    let mut out = Vec::new();
    for item in v.as_array().cloned().unwrap_or_default() {
        let src = item.get("src").and_then(Value::as_str).unwrap_or("").to_string();
        if src.is_empty() || src == "about:blank" {
            continue;
        }
        out.push(Foreign {
            src,
            name: item.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
            host: item.get("host").and_then(Value::as_str).unwrap_or("").to_string(),
        });
    }
    Ok(out)
}

/// Attach to the child target behind one of those iframes.
///
/// `needle` matches the host, the frame name or the src, so `access.worldpay.com`,
/// `access-worldpay-pan` and the full URL all work.
pub async fn attach(cdp: &Cdp, needle: &str) -> Result<Attached> {
    let frames = foreign(cdp).await?;
    if frames.is_empty() {
        return Err(anyhow!("this page has no cross-origin frames"));
    }
    let want = needle.trim().to_lowercase();
    let pick = frames
        .iter()
        .find(|f| {
            f.host.to_lowercase().contains(&want)
                || f.name.to_lowercase().contains(&want)
                || f.src.to_lowercase().contains(&want)
        })
        .ok_or_else(|| {
            let known = frames
                .iter()
                .map(|f| {
                    if f.name.is_empty() {
                        f.host.clone()
                    } else {
                        format!("{} ({})", f.name, f.host)
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            anyhow!("no cross-origin frame matches {needle:?}; frames: {known}")
        })?;

    let r = cdp.call("Target.getTargets", json!({})).await?;
    let infos = r
        .get("targetInfos")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let base = pick.src.split('?').next().unwrap_or(&pick.src).to_string();
    let mut target_id: Option<String> = None;
    // Exact URL first: three Worldpay frames share the same path and differ
    // only in `?type=pan|expiry|cvv`, so a prefix match would pick the wrong one.
    for exact in [true, false] {
        for t in &infos {
            if t.get("type").and_then(Value::as_str) != Some("iframe") {
                continue;
            }
            let url = t.get("url").and_then(Value::as_str).unwrap_or("");
            let hit = if exact { url == pick.src } else { url.starts_with(&base) };
            if hit {
                target_id = t.get("targetId").and_then(Value::as_str).map(str::to_string);
                break;
            }
        }
        if target_id.is_some() {
            break;
        }
    }
    let target_id = target_id.ok_or_else(|| {
        anyhow!(
            "the frame {} is in the DOM but has no CDP target (it may not have loaded yet)",
            pick.src
        )
    })?;
    let att = cdp
        .call(
            "Target.attachToTarget",
            json!({"targetId": target_id, "flatten": true}),
        )
        .await?;
    let session = att
        .get("sessionId")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("CDP refused to attach to the frame"))?
        .to_string();
    Ok(Attached {
        session,
        url: pick.src.clone(),
        host: pick.host.clone(),
        name: pick.name.clone(),
    })
}

/// Detach a session so repeated snapshots do not pile up attachments.
pub async fn detach(cdp: &Cdp, session: &str) {
    let _ = cdp
        .call("Target.detachFromTarget", json!({"sessionId": session}))
        .await;
}

/// Rows for the snapshot: the controls inside every cross-origin frame.
///
/// Refs are numbered `#f1`, `#f2`… so they can never collide with the page's
/// own `#1`, `#2`… and `act` can tell the two apart without guessing.
pub async fn rows(cdp: &Cdp) -> Result<String> {
    let frames = foreign(cdp).await?;
    if frames.is_empty() {
        return Ok(String::new());
    }
    let mut out = String::new();
    let mut offset = 0usize;
    for f in &frames {
        // Captcha and analytics frames are noise: their buttons are disabled
        // internals nobody presses, and they bury the real fields.
        let noisy = f.host.contains("recaptcha")
            || f.src.contains("recaptcha")
            || f.host.contains("useinsider")
            || f.host.contains("paypal.com");
        if noisy {
            continue;
        }
        let needle = if f.name.is_empty() { f.host.clone() } else { f.name.clone() };
        let Ok(a) = attach(cdp, &needle).await else {
            continue;
        };
        let js = FRAME_ROWS_JS.replace("__OFFSET__", &offset.to_string());
        let v = cdp.eval_in(Some(&a.session), &js).await;
        detach(cdp, &a.session).await;
        let Ok(v) = v else { continue };
        let count = v.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
        let rows = v.get("rows").and_then(Value::as_str).unwrap_or("");
        if count > 0 {
            out.push_str(&format!(
                "\n--- frame {} ({}) ---\n{}\n",
                if a.name.is_empty() { a.host.clone() } else { a.name.clone() },
                a.host,
                rows
            ));
            offset += count;
        }
    }
    Ok(out)
}

const FRAME_ROWS_JS: &str = r##"(() => {
  const OFF = __OFFSET__;
  const SEL = 'a[href],button,input,select,textarea,[role=button],[role=checkbox],[role=radio],[role=switch],[contenteditable=""],[contenteditable=true]';
  const vis = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    const s = getComputedStyle(el);
    if (s.visibility === 'hidden' || s.display === 'none') return false;
    if (parseFloat(s.opacity || '1') === 0) return false;
    return true;
  };
  const lab = (el) => {
    const a = (el.getAttribute('aria-label') || '').trim();
    if (a) return a;
    const ph = (el.getAttribute('placeholder') || '').trim();
    if (ph) return ph;
    if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
      const v = (el.value || '').trim();
      if (v) return v;
    }
    const t = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
    if (t) return t;
    const id = (el.getAttribute('id') || '').trim();
    return id;
  };
  const kind = (el) => {
    const tag = el.tagName.toLowerCase();
    if (tag === 'input') {
      const ty = (el.getAttribute('type') || 'text').toLowerCase();
      if (ty === 'checkbox' || ty === 'radio') return ty;
      if (ty === 'submit' || ty === 'button') return 'button';
      return 'input';
    }
    if (tag === 'a') return 'link';
    if (tag === 'select') return 'select';
    if (tag === 'textarea') return 'textarea';
    if (tag === 'button') return 'button';
    return el.getAttribute('role') || 'clickable';
  };
  const state = (el) => {
    const bits = [];
    if (el.disabled) bits.push('disabled');
    if (el.type === 'checkbox' || el.type === 'radio') bits.push(el.checked ? 'on' : 'off');
    if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
      const v = (el.value || '').trim();
      if (v) bits.push('value=' + JSON.stringify(v.slice(0, 40)));
    }
    return bits.join(' ');
  };
  const rows = [];
  let n = 0;
  for (const el of document.querySelectorAll(SEL)) {
    if (!vis(el)) continue;
    n += 1;
    const ref = 'f' + (OFF + n);
    el.setAttribute('data-kaede-ref', ref);
    const st = state(el);
    rows.push('#' + ref + ' ' + kind(el) + ' ' + JSON.stringify(lab(el).slice(0, 80)) + (st ? ' ' + st : ''));
  }
  return {count: n, rows: rows.join('\n')};
})()"##;

/// Turn a target into a selector usable inside a frame.
///
/// `#f3` is a ref handed out by the snapshot; `css=…` and a bare selector are
/// passed through. Returns `None` when the target cannot mean a frame field.
fn frame_selector(target: &str) -> Option<String> {
    let t = target.trim();
    if let Some(rest) = t.strip_prefix('#') {
        if let Some(num) = rest.strip_prefix('f') {
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                return Some(format!("[data-kaede-ref=\"f{num}\"]"));
            }
        }
        return None;
    }
    if let Some(css) = t.strip_prefix("css=") {
        return Some(css.to_string());
    }
    if t.starts_with('.') || t.starts_with('[') || t.contains('[') || t.contains('#') {
        return Some(t.to_string());
    }
    None
}

/// Is this target a ref that only exists inside a cross-origin frame?
pub fn is_foreign_ref(target: &str) -> bool {
    target
        .trim()
        .strip_prefix('#')
        .and_then(|r| r.strip_prefix('f'))
        .map(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
        .unwrap_or(false)
}

/// Fill a field that lives in a cross-origin frame.
///
/// `Input.insertText` is used instead of setting `.value`: these widgets keep
/// their own state and listen to real input, and a synthetic assignment leaves
/// the form thinking the field is empty.
pub async fn fill(cdp: &Cdp, target: &str, value: &str) -> Result<String> {
    let sel = frame_selector(target)
        .ok_or_else(|| anyhow!("{target:?} is not a frame ref or a CSS selector"))?;
    let frames = foreign(cdp).await?;
    for f in &frames {
        let needle = if f.name.is_empty() { f.host.clone() } else { f.name.clone() };
        let Ok(a) = attach(cdp, &needle).await else {
            continue;
        };
        let probe = format!(
            "(() => {{ const el = document.querySelector({}); if (!el) return 'no'; \
             el.scrollIntoView({{block: 'center'}}); el.focus(); \
             try {{ el.select(); }} catch (e) {{}} \
             return 'ok:' + el.tagName.toLowerCase(); }})()",
            serde_json::to_string(&sel)?
        );
        let hit = cdp.eval_str_in(Some(&a.session), &probe).await.unwrap_or_default();
        if !hit.starts_with("ok") {
            detach(cdp, &a.session).await;
            continue;
        }
        let ins = cdp
            .call_in(Some(&a.session), "Input.insertText", json!({"text": value}))
            .await;
        let read = cdp
            .eval_str_in(
                Some(&a.session),
                &format!(
                    "(() => {{ const el = document.querySelector({}); return el ? (el.value || '') : ''; }})()",
                    serde_json::to_string(&sel)?
                ),
            )
            .await
            .unwrap_or_default();
        detach(cdp, &a.session).await;
        ins?;
        let shown = if read.is_empty() { "(empty)".to_string() } else { read };
        return Ok(format!(
            "filled {} in frame {} with {shown:?}",
            hit.trim_start_matches("ok:"),
            if a.name.is_empty() { a.host.clone() } else { a.name.clone() }
        ));
    }
    Err(anyhow!(
        "no cross-origin frame has a field matching {target:?}"
    ))
}

/// Click a control that lives in a cross-origin frame.
///
/// The pointer cannot be aimed from here: the frame has its own viewport and
/// the page coordinates do not translate. `el.click()` fires the handler, which
/// is what a button inside a payment widget needs.
pub async fn click(cdp: &Cdp, target: &str) -> Result<String> {
    let sel = frame_selector(target)
        .ok_or_else(|| anyhow!("{target:?} is not a frame ref or a CSS selector"))?;
    let frames = foreign(cdp).await?;
    for f in &frames {
        let needle = if f.name.is_empty() { f.host.clone() } else { f.name.clone() };
        let Ok(a) = attach(cdp, &needle).await else {
            continue;
        };
        let js = format!(
            "(() => {{ const el = document.querySelector({}); if (!el) return 'no'; \
             el.scrollIntoView({{block: 'center'}}); el.click(); \
             return 'ok:' + el.tagName.toLowerCase(); }})()",
            serde_json::to_string(&sel)?
        );
        let hit = cdp.eval_str_in(Some(&a.session), &js).await.unwrap_or_default();
        detach(cdp, &a.session).await;
        if hit.starts_with("ok") {
            return Ok(format!(
                "clicked {} in frame {}",
                hit.trim_start_matches("ok:"),
                if a.name.is_empty() { a.host.clone() } else { a.name.clone() }
            ));
        }
    }
    Err(anyhow!(
        "no cross-origin frame has a control matching {target:?}"
    ))
}
