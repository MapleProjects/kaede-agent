//! Reading a page and acting on it.
//!
//! The whole point of this module is that one call answers "what is on this
//! page and what can I press". The snapshot is produced by a single JavaScript
//! evaluation that walks the DOM, numbers every interactive element and hands
//! back compact rows. Numbering is stored in a `data-kaede-ref` attribute, so
//! the next call can say `#7` and mean the same element even if the page
//! re-rendered in between.

use anyhow::{Result, anyhow};
use serde_json::{Value, json};

use super::cdp::Cdp;

/// Rows handed to the model before the list is truncated. A page with 300
/// links is not more useful than one with 60: the agent scrolls or filters.
const MAX_ROWS: usize = 60;

/// Hard ceiling on the readable text handed to the model. Without it a long
/// article or a chat log pushes megabytes into the context, and the old
/// node-count guard (`out.length > 400`) was checked only when entering
/// `walk`, so it neither bounded the size nor let the agent see anything past
/// the same fixed prefix of the page.
const MAX_TEXT_CHARS: usize = 12_000;

/// The snapshot script. Kept as one expression so it costs one round trip.
///
/// Rules that matter:
///   * a control that wraps a label is reported once, not twice;
///   * anything invisible is dropped, because a hidden "Aceptar" is a trap;
///   * the row carries the state that changes the decision (checked, value,
///     disabled), so the agent does not have to ask again.
const SNAPSHOT_JS: &str = r##"
(() => {
  const MAX = __MAX__;
  const seen = new Set();
  let n = 0;
  const rows = [];
  // `[data-tooltip]` and `[aria-label]` are in the list because modern apps
  // (Gmail, Notion, Linear) build buttons out of plain divs that carry only a
  // tooltip. Without them the snapshot shows the wrapper and the agent clicks
  // the wrong node.
  const SEL = [
    'a[href]','button','input','select','textarea','summary',
    '[role=button]','[role=link]','[role=checkbox]','[role=radio]',
    '[role=tab]','[role=menuitem]','[role=switch]','[role=combobox]',
    '[role=option]','[role=searchbox]','[role=textbox]',
    '[contenteditable=""]','[contenteditable="true"]','[onclick]',
    '[tabindex]:not([tabindex="-1"])','[data-tooltip]','[aria-label]'
  ].join(',');

  const visible = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    const s = getComputedStyle(el);
    if (s.visibility === 'hidden' || s.display === 'none') return false;
    if (parseFloat(s.opacity || '1') === 0) return false;
    if (el.closest('[aria-hidden="true"]')) return false;
    return true;
  };

  // A checkbox styled by a framework is a 0x0 or opacity:0 <input> next to a
  // painted <label>. `visible()` drops it, so the snapshot never showed it and
  // the agent had to fall back to raw JS to tick a box that is plainly on
  // screen. Report it with the label's text instead.
  const hiddenToggle = (el) => {
    if (el.tagName !== 'INPUT') return false;
    const ty = (el.getAttribute('type') || '').toLowerCase();
    if (ty !== 'checkbox' && ty !== 'radio') return false;
    const lab = (el.labels && el.labels[0]) || el.closest('label');
    if (!lab) return false;
    const r = lab.getBoundingClientRect();
    return r.width >= 2 && r.height >= 2;
  };
  const reportable = (el) => visible(el) || hiddenToggle(el);

  const label = (el) => {
    const t = (el.getAttribute('aria-label') || '').trim();
    if (t) return t;
    const tip = (el.getAttribute('data-tooltip') || '').trim();
    if (tip) return tip;
    const ph = (el.getAttribute('placeholder') || '').trim();
    if (ph) return ph;
    if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
      const v = (el.value || '').trim();
      if (v) return v;
    }
    const txt = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
    if (txt) return txt;
    // A hidden checkbox carries its words on the <label>, not on itself.
    const lab = (el.labels && el.labels[0]) || el.closest('label');
    if (lab) {
      const lt = (lab.innerText || lab.textContent || '').replace(/\s+/g, ' ').trim();
      if (lt) return lt;
    }
    const alt = el.querySelector('img[alt]');
    if (alt) return (alt.getAttribute('alt') || '').trim();
    const title = (el.getAttribute('title') || '').trim();
    return title;
  };

  const kind = (el) => {
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'button') return 'button';
    if (tag === 'select') return 'select';
    if (tag === 'textarea') return 'textarea';
    if (tag === 'input') {
      const ty = (el.getAttribute('type') || 'text').toLowerCase();
      if (ty === 'checkbox' || ty === 'radio') return ty;
      if (ty === 'submit' || ty === 'button') return 'button';
      if (ty === 'search') return 'search';
      return 'input';
    }
    const role = el.getAttribute('role');
    if (role) return role;
    if (el.isContentEditable) return 'editable';
    return 'clickable';
  };

  const state = (el) => {
    const bits = [];
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') bits.push('disabled');
    const role = (el.getAttribute('role') || '').toLowerCase();
    if (el.type === 'checkbox' || el.type === 'radio' || role === 'switch' || role === 'checkbox' || role === 'radio') {
      bits.push(el.checked || el.getAttribute('aria-checked') === 'true' ? 'on' : 'off');
    }
    if (el.tagName === 'SELECT') {
      const o = el.options[el.selectedIndex];
      if (o) bits.push('value=' + JSON.stringify(o.text.trim().slice(0, 40)));
    } else if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
      const v = (el.value || '').trim();
      if (v) bits.push('value=' + JSON.stringify(v.slice(0, 40)));
    }
    if (el.getAttribute('aria-expanded')) bits.push('expanded=' + el.getAttribute('aria-expanded'));
    if (el.required) bits.push('required');
    return bits.join(' ');
  };

  // Same-origin iframes hold real controls: Proton's composer, Stripe's card
  // fields, embedded editors. A snapshot that ignores them shows an empty page
  // while the field the agent needs is right there. Shadow roots matter for the
  // same reason: Discord, YouTube and most design-system components render
  // their controls inside a shadow root, and a snapshot that only walks
  // `document` reports "no controls" for a page full of buttons.
  const docs = [document];
  const foreign = [];
  const collect = (doc) => {
    for (const f of doc.querySelectorAll('iframe')) {
      try {
        const d = f.contentDocument;
        if (d && d.documentElement) { docs.push(d); collect(d); }
        else foreign.push(f);
      } catch (e) { foreign.push(f); }
    }
  };
  collect(document);
  const all = [];
  const pushAll = (root) => {
    for (const el of root.querySelectorAll(SEL)) all.push(el);
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) pushAll(el.shadowRoot);
    }
  };
  for (const d of docs) pushAll(d);
  for (const el of all) {
    if (n >= MAX) break;
    if (seen.has(el)) continue;
    if (!reportable(el)) continue;
    // A control inside another control is the same target: report the outer.
    const outer = el.parentElement && el.parentElement.closest(SEL);
    if (outer && outer !== el && reportable(outer)) continue;
    const text = label(el);
    const k = kind(el);
    if (!text && k !== 'input' && k !== 'textarea' && k !== 'search' && k !== 'editable') {
      // Nameless icon buttons are still pressable; give them a coordinate.
      const r = el.getBoundingClientRect();
      n += 1;
      el.setAttribute('data-kaede-ref', String(n));
      rows.push('#' + n + ' ' + k + ' @' + Math.round(r.left + r.width / 2) + ',' +
                Math.round(r.top + r.height / 2) + ' (no label)');
      continue;
    }
    n += 1;
    el.setAttribute('data-kaede-ref', String(n));
    const st = state(el);
    rows.push('#' + n + ' ' + k + ' ' + JSON.stringify(text.slice(0, 80)) + (st ? ' ' + st : ''));
  }

  const total = all.filter(reportable).length;
  // The query string is dropped: an OAuth redirect carries thousands of
  // characters of percent-encoding that cost more tokens than the whole
  // control list and tell the agent nothing about the page.
  const shortUrl = location.origin + location.pathname;
  // A cross-origin frame is a wall the DOM cannot cross: a captcha, a payment
  // widget, an embedded login. Saying so up front stops the agent from
  // retrying selectors that can never match.
  const foreignHosts = [...new Set(foreign.map((f) => {
    try { return new URL(f.src, location.href).host; } catch (e) { return 'iframe'; }
  }))];
  const head = 'url=' + shortUrl + '\ntitle=' + JSON.stringify(document.title) +
    '\nviewport=' + innerWidth + 'x' + innerHeight +
    ' scroll=' + Math.round(scrollY) + '/' + Math.round(document.body ? document.body.scrollHeight : 0) +
    ' controls=' + total +
    (foreignHosts.length ? '\ncross-origin frames=' + foreignHosts.length + ' (' + foreignHosts.join(', ') + ') — their fields are listed below as #fN' : '');
  const tail = total > n ? '\n... ' + (total - n) + ' more (scroll, or use text=true)' : '';
  return head + '\n' + rows.join('\n') + tail;
})()
"##;

/// Readable text, top to bottom, for when the agent needs to read rather than
/// press. Skips script/style and collapses whitespace.
const TEXT_JS: &str = r##"
(() => {
  const skip = new Set(['SCRIPT','STYLE','NOSCRIPT','SVG','IFRAME']);
  const MAX_CHARS = __MAX_CHARS__;
  const out = [];
  let used = 0;
  let cut = false;
  // The budget is enforced per text node, not per walk() call: a single
  // element can hold thousands of direct text children, and the old guard
  // never saw them.
  const push = (t) => {
    if (cut) return;
    if (used + t.length + 1 > MAX_CHARS) {
      const room = MAX_CHARS - used - 1;
      if (room > 0) {
        out.push(t.slice(0, room));
        used += room + 1;
      }
      cut = true;
      return;
    }
    out.push(t);
    used += t.length + 1;
  };
  const walk = (node) => {
    if (cut) return;
    for (const child of node.childNodes) {
      if (cut) return;
      if (child.nodeType === 3) {
        const t = child.textContent.replace(/\s+/g, ' ').trim();
        if (t) push(t);
      } else if (child.nodeType === 1 && !skip.has(child.tagName)) {
        const s = getComputedStyle(child);
        if (s.display === 'none' || s.visibility === 'hidden') continue;
        // A shadow root is where design-system components keep their text.
        if (child.shadowRoot) walk(child.shadowRoot);
        walk(child);
      }
    }
  };
  walk(document.body || document.documentElement);
  const body = out.join('\n');
  // Say so when the text was cut: a silent prefix reads as "the page ends
  // here" and the agent stops looking for the rest.
  return cut
    ? body + '\n... (text cut at ' + MAX_CHARS + ' chars; use a selector or scroll to read further)'
    : body;
})()
"##;

fn text_js() -> String {
    TEXT_JS.replace("__MAX_CHARS__", &MAX_TEXT_CHARS.to_string())
}

pub async fn snapshot(cdp: &Cdp, full: bool) -> Result<String> {
    let js = SNAPSHOT_JS.replace("__MAX__", &MAX_ROWS.to_string());
    let mut out = cdp.eval_str(&js).await?;
    // A cross-origin frame is a separate CDP target, not a wall: its fields are
    // listed here so the agent can fill a card number that the DOM cannot see.
    if let Ok(rows) = super::frames::rows(cdp).await {
        out.push_str(&rows);
    }
    if full {
        let text = cdp.eval_str(&text_js()).await?;
        if !text.is_empty() {
            out.push_str("\n--- text ---\n");
            out.push_str(&text);
        }
    }
    Ok(out)
}

pub async fn text(cdp: &Cdp) -> Result<String> {
    let t = cdp.eval_str(&text_js()).await?;
    if t.is_empty() {
        return Ok("(no readable text on this page)".into());
    }
    Ok(t)
}

/// Turn a target string into a JavaScript expression that yields one element.
///
/// Accepted forms, matching what `see` prints:
///   `#7`            the numbered element from the last snapshot
///   `text=Foo`      the smallest visible control whose label contains Foo
///   `css=.foo`      a CSS selector
///   `x,y` / `@x,y`  whatever is at that point
/// JavaScript that collects every document this page can reach.
///
/// Rich-text editors (Proton's composer, Gmail's older compose, Stripe's card
/// fields, every embedded payment widget) live inside an iframe. A resolver
/// that only looks at `document` reports "nothing matches" for a field that is
/// plainly on screen, which is the most expensive kind of wrong answer: the
/// agent retries with different selectors instead of learning the truth.
/// Same-origin frames are searched; cross-origin ones are skipped silently
/// because touching them throws.
const ROOTS_JS: &str = r#"
  const roots = () => {
    const out = [document];
    const walk = (doc) => {
      for (const f of doc.querySelectorAll('iframe')) {
        try {
          const d = f.contentDocument;
          if (d && d.documentElement) { out.push(d); walk(d); }
        } catch (e) { /* cross-origin: not ours to read */ }
      }
    };
    walk(document);
    return out;
  };
  // Shadow roots hold the real controls of every design-system component
  // (Discord, YouTube, GitHub's newer UI). A resolver that ignores them says
  // "nothing matches" for a button that is plainly on screen.
  const deepQuery = (root, sel) => {
    const hit = root.querySelector(sel);
    if (hit) return hit;
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) {
        const inner = deepQuery(el.shadowRoot, sel);
        if (inner) return inner;
      }
    }
    return null;
  };
  const findIn = (sel) => {
    for (const d of roots()) {
      const el = deepQuery(d, sel);
      if (el) return el;
    }
    return null;
  };
"#;

fn resolve_js(target: &str) -> Result<String> {
    let t = target.trim();
    if t.is_empty() {
        return Err(anyhow!("target is empty"));
    }
    if let Some(num) = t.strip_prefix('#') {
        let n: u32 = num
            .parse()
            .map_err(|_| anyhow!("{t:?} is not a ref; refs look like #7"))?;
        return Ok(format!(
            "(() => {{ {ROOTS_JS} return findIn('[data-kaede-ref=\"{n}\"]'); }})()"
        ));
    }
    if let Some(sel) = t.strip_prefix("css=") {
        let escaped = sel.replace('\\', "\\\\").replace('\'', "\\'");
        return Ok(format!(
            "(() => {{ {ROOTS_JS} return findIn('{escaped}'); }})()"
        ));
    }
    if let Some(needle) = t.strip_prefix("text=").or_else(|| t.strip_prefix('~')) {
        let escaped = needle
            .replace('\\', "\\\\")
            .replace('\'', "\\'")
            .replace('\n', " ");
        return Ok(format!(
            r##"(() => {{
  {ROOTS_JS}
  const want = '{escaped}'.toLowerCase();
  // `[data-tooltip]` and `[aria-label]` matter: Gmail's Send button is a plain
  // div with no role and no <button> around it, so a selector built only from
  // semantic tags finds the wrapper instead of the control and the click lands
  // on empty space.
  const SEL = 'a[href],button,input,select,textarea,summary,[role=button],[role=link],[role=checkbox],[role=radio],[role=tab],[role=menuitem],[role=switch],[role=combobox],[contenteditable=""],[contenteditable=true],[onclick],[tabindex]:not([tabindex="-1"]),[data-tooltip],[aria-label]';
  const vis = (el) => {{
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    const s = getComputedStyle(el);
    return s.visibility !== 'hidden' && s.display !== 'none';
  }};
  const lab = (el) => ((el.getAttribute('aria-label') || '') + ' ' +
    (el.getAttribute('data-tooltip') || '') + ' ' +
    (el.getAttribute('placeholder') || '') + ' ' +
    (el.innerText || el.textContent || '')).replace(/\s+/g, ' ').trim().toLowerCase();
  // The real control is often an ancestor of the node that carries the words:
  // the text sits in a span, the handler on the div around it. Walk up to the
  // nearest thing that looks pressable.
  const pressable = (el) => {{
    let c = el;
    for (let i = 0; i < 5 && c; i++) {{
      const s = getComputedStyle(c);
      if (s.cursor === 'pointer' || c.onclick || c.getAttribute('role') === 'button' ||
          c.tagName === 'BUTTON' || c.tagName === 'A' || c.hasAttribute('data-tooltip')) return c;
      c = c.parentElement;
    }}
    return el;
  }};
  const all = [];
  const pushAll = (root) => {{
    for (const el of root.querySelectorAll(SEL)) all.push(el);
    for (const el of root.querySelectorAll('*')) {{
      if (el.shadowRoot) pushAll(el.shadowRoot);
    }}
  }};
  for (const d of roots()) pushAll(d);
  const hits = all
    .filter((el) => vis(el) && lab(el).includes(want))
    .map(pressable)
    .filter((el, i, arr) => arr.indexOf(el) === i && vis(el));
  if (!hits.length) return null;
  // Exact label first, then the smallest control: "Enviar" should beat
  // "Enviar más tarde" and a 500 px container should lose to a 73 px button.
  const exact = hits.filter((el) => lab(el).trim() === want);
  const pool = exact.length ? exact : hits;
  pool.sort((a, b) => {{
    const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
    return ra.width * ra.height - rb.width * rb.height;
  }});
  return pool[0];
}})()"##
        ));
    }
    let point = t.strip_prefix('@').unwrap_or(t);
    if let Some((x, y)) = point.split_once(',') {
        if let (Ok(x), Ok(y)) = (x.trim().parse::<f64>(), y.trim().parse::<f64>()) {
            return Ok(format!("document.elementFromPoint({x}, {y})"));
        }
    }
    // A bare CSS selector is what a person writes when they mean a field:
    // `input[type=password]`, `#identifierId`, `.btn-primary`. Treating it as
    // text made `fill` answer "nothing matches that target" on Google's login
    // form, where the only sensible reading is the CSS one. Anything that
    // looks like a selector is tried as CSS first and falls back to text when
    // it matches nothing, so a bare word still means what it always meant.
    if looks_like_css(t) {
        let css = resolve_js(&format!("css={t}"))?;
        let text = resolve_js(&format!("text={t}"))?;
        return Ok(format!(
            "(() => {{ const el = {css}; return el || {text}; }})()"
        ));
    }
    // A bare word is treated as text, which is what a person would mean.
    resolve_js(&format!("text={t}"))
}

/// Does this target read as a CSS selector rather than as a label?
///
/// Only the unambiguous shapes count: a leading `#`/`.`/`[`, an attribute or
/// pseudo selector, a combinator, or a tag name on its own. A plain word
/// ("Enviar", "Buscar") stays text, which is what a person means.
fn looks_like_css(t: &str) -> bool {
    let s = t.trim();
    if s.is_empty() || s.contains(' ') && !s.contains('[') && !s.contains('>') {
        return false;
    }
    if s.starts_with('#') || s.starts_with('.') || s.starts_with('[') {
        return true;
    }
    if s.contains('[') || s.contains('>') || s.contains(':') || s.contains('+') || s.contains('~') {
        return true;
    }
    matches!(
        s.to_ascii_lowercase().as_str(),
        "a" | "button" | "input" | "select" | "textarea" | "form" | "label" | "img" | "table" | "tr" | "td" | "li" | "ul" | "div" | "span" | "iframe"
    )
}

/// Public wrapper so the tool layer can reuse the resolver for hover/select.
pub fn resolve_public(target: &str) -> Result<String> {
    resolve_js(target)
}

/// Make sure the tab is the one in front before sending input.
///
/// Chrome drops `Input.dispatchMouseEvent` for a tab that is not the active
/// one: the call succeeds, the page never sees the event, and the agent reads
/// the unchanged page as "the button did nothing". With several tabs open this
/// happens most of the time, so it is done before every click.
pub async fn focus(cdp: &Cdp) -> Result<()> {
    cdp.call("Page.bringToFront", json!({})).await?;
    Ok(())
}

/// Public wrapper for the centre lookup.
pub async fn centre_public(cdp: &Cdp, expr: &str) -> Result<(f64, f64, String)> {
    centre_of(cdp, expr).await
}

/// Scroll the element into view and return its centre in viewport coordinates.
async fn centre_of(cdp: &Cdp, expr: &str) -> Result<(f64, f64, String)> {
    let js = format!(
        r##"(() => {{
  const el = {expr};
  if (!el) return null;
  el.scrollIntoView({{block: 'center', inline: 'center'}});
  const r = el.getBoundingClientRect();
  if (r.width < 1 || r.height < 1) return null;
  const tag = el.tagName.toLowerCase();
  const txt = ((el.getAttribute('aria-label') || '') + ' ' + (el.innerText || el.textContent || '')).replace(/\s+/g, ' ').trim().slice(0, 60);
  return {{x: r.left + r.width / 2, y: r.top + r.height / 2, tag: tag, text: txt}};
}})()"##
    );
    let v = cdp.eval(&js).await?;
    if v.is_null() {
        return Err(anyhow!(
            "nothing matches that target, or it has no size on screen"
        ));
    }
    let x = v.get("x").and_then(Value::as_f64).unwrap_or(0.0);
    let y = v.get("y").and_then(Value::as_f64).unwrap_or(0.0);
    let tag = v.get("tag").and_then(Value::as_str).unwrap_or("?").to_string();
    let text = v.get("text").and_then(Value::as_str).unwrap_or("").to_string();
    Ok((x, y, format!("{tag} {text:?}")))
}

/// A real mouse click at the element's centre.
///
/// `element.click()` is cheaper but skips the pointer events that menus,
/// drag handles and canvas widgets listen for. Dispatching the events a mouse
/// produces is what makes those work.
///
/// The coordinates are re-read after scrolling and the click is verified
/// against `elementFromPoint`: a click that lands on a cookie banner or on
/// empty space looks exactly like a click that worked, and the agent then
/// reads the unchanged page as "the button did nothing".
pub async fn click(cdp: &Cdp, target: &str) -> Result<String> {
    focus(cdp).await.ok();

    // A ref handed out for a cross-origin frame only exists inside that frame.
    if super::frames::is_foreign_ref(target) {
        return super::frames::click(cdp, target).await;
    }

    // A raw `x,y` is already a point on screen. Resolving it to an element and
    // scrolling that element into view would move the page and the click would
    // land somewhere else entirely.
    let point = target.trim().trim_start_matches('@');
    if let Some((a, b)) = point.split_once(',') {
        if let (Ok(px), Ok(py)) = (a.trim().parse::<f64>(), b.trim().parse::<f64>()) {
            cdp.call(
                "Input.dispatchMouseEvent",
                json!({"type": "mouseMoved", "x": px, "y": py, "button": "none", "buttons": 0}),
            )
            .await?;
            cdp.call(
                "Input.dispatchMouseEvent",
                json!({"type": "mousePressed", "x": px, "y": py, "button": "left", "buttons": 1, "clickCount": 1}),
            )
            .await?;
            cdp.call(
                "Input.dispatchMouseEvent",
                json!({"type": "mouseReleased", "x": px, "y": py, "button": "left", "buttons": 0, "clickCount": 1}),
            )
            .await?;
            return Ok(format!("clicked at @{px},{py}"));
        }
    }

    let expr = resolve_js(target)?;
    let (x, y, what) = match centre_of(cdp, &expr).await {
        Ok(v) => v,
        // Not in this document: it may be a field inside a cross-origin frame.
        Err(e) => match super::frames::click(cdp, target).await {
            Ok(r) => return Ok(r),
            Err(_) => return Err(e),
        },
    };

    // Scrolling moves the element, and a page that reflows on scroll moves it
    // again. Give the layout a frame to settle, then take the centre again.
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;
    let (x, y, what) = match centre_of(cdp, &expr).await {
        Ok(v) => v,
        Err(_) => (x, y, what),
    };

    // What is actually under that point? If it is not the element or something
    // inside it, the click would land on an overlay.
    let probe = format!(
        r##"(() => {{
  const el = {expr};
  const hit = document.elementFromPoint({x}, {y});
  if (!hit) return 'nothing';
  if (hit === el || el.contains(hit) || hit.contains(el)) return 'ok';
  // A button is usually a wrapper around a span of text, and the point can
  // land on a sibling of the node the selector matched. Walk both up a few
  // levels: if they meet at the same control, the click is on target.
  const up = (n, k) => {{ let c = n; for (let i = 0; i < k && c; i++) c = c.parentElement; return c; }};
  for (let k = 1; k <= 4; k++) {{
    if (up(el, k) && up(el, k) === up(hit, k)) return 'ok';
  }}
  return hit.tagName.toLowerCase() + (hit.id ? '#' + hit.id : '') +
    (hit.className && typeof hit.className === 'string' ? '.' + hit.className.split(' ')[0] : '');
}})()"##
    );
    // The guard only makes sense for a named target. With `x,y` the caller has
    // already chosen the point, and re-resolving it after the scroll would
    // compare two different elements and refuse a click that is fine.
    let is_point = target
        .trim()
        .trim_start_matches('@')
        .split_once(',')
        .map(|(a, b)| a.trim().parse::<f64>().is_ok() && b.trim().parse::<f64>().is_ok())
        .unwrap_or(false);
    let mut covered_by = String::new();
    if !is_point {
        let under = cdp.eval_str(&probe).await.unwrap_or_else(|_| "ok".into());
        if under != "ok" && under != "nothing" {
            covered_by = under;
        }
    }

    if covered_by.is_empty() {
        cdp.call(
            "Input.dispatchMouseEvent",
            json!({"type": "mouseMoved", "x": x, "y": y, "button": "none", "buttons": 0}),
        )
        .await?;
        cdp.call(
            "Input.dispatchMouseEvent",
            json!({"type": "mousePressed", "x": x, "y": y, "button": "left", "buttons": 1, "clickCount": 1}),
        )
        .await?;
        cdp.call(
            "Input.dispatchMouseEvent",
            json!({"type": "mouseReleased", "x": x, "y": y, "button": "left", "buttons": 0, "clickCount": 1}),
        )
        .await?;
        return Ok(format!("clicked {what} at @{},{x}", y as i64));
    }

    // Something is on top of the point. It is often a scrim with z-index -1 or
    // a zero-size overlay that `elementFromPoint` still reports, so refusing
    // the click would block a button that works perfectly well. Fall back to
    // the element's own click handler and say so, so the agent knows the
    // pointer events were skipped.
    let js = format!(
        "(() => {{ const el = {expr}; if (!el) return 'gone'; el.click(); return 'ok'; }})()"
    );
    match cdp.eval_str(&js).await {
        Ok(r) if r == "ok" => Ok(format!(
            "clicked {what} through its own handler (a <{covered_by}> sits over the point, \
             so the mouse events were skipped)"
        )),
        _ => Err(anyhow!(
            "the click would land on <{covered_by}>, not on {what}, and the element has no \
             click handler to fall back to"
        )),
    }
}

/// Tick or untick a checkbox/radio/switch, instantly and without a mouse.
///
/// `el.click()` alone is not enough: a framework-styled checkbox is a 0x0 or
/// `opacity:0` <input> whose painted box is the <label>, and a custom control
/// is a div with `role=checkbox` and `aria-checked`. Both are handled here, and
/// the resulting state is read back so the agent never assumes it worked.
pub async fn set_checked(cdp: &Cdp, target: &str, want: bool) -> Result<String> {
    let expr = resolve_js(target)?;
    let js = format!(
        r##"(() => {{
  const el = {expr};
  if (!el) return 'no-match';
  const want = {want};
  const isInput = el.tagName === 'INPUT' && (el.type === 'checkbox' || el.type === 'radio');
  const role = (el.getAttribute('role') || '').toLowerCase();
  const isAria = role === 'checkbox' || role === 'switch' || role === 'radio';
  if (!isInput && !isAria) return 'not-a-checkbox:' + el.tagName.toLowerCase();
  const read = () => isInput ? !!el.checked : el.getAttribute('aria-checked') === 'true';
  const before = read();
  if (before === want) return 'already=' + before;
  // A hidden input cannot be clicked by a pointer, but its label can, and the
  // label is what the user sees. Clicking the label fires the same change.
  const lab = (el.labels && el.labels[0]) || el.closest('label');
  const box = el.getBoundingClientRect();
  const hidden = box.width < 2 || box.height < 2;
  if (isInput && hidden && lab) lab.click();
  else el.click();
  let now = read();
  // Some widgets only react to a real change event, not to click().
  if (now !== want) {{
    if (isInput) {{
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'checked');
      if (setter && setter.set) setter.set.call(el, want); else el.checked = want;
    }} else {{
      el.setAttribute('aria-checked', want ? 'true' : 'false');
    }}
    el.dispatchEvent(new Event('input', {{bubbles: true}}));
    el.dispatchEvent(new Event('change', {{bubbles: true}}));
    now = read();
  }}
  return (now === want ? 'ok=' : 'failed=') + now;
}})()"##
    );
    let r = cdp.eval_str(&js).await?;
    if r.starts_with("no-match") || r.starts_with("not-a-checkbox") {
        return Err(anyhow!("{r}"));
    }
    if r.starts_with("failed=") {
        return Err(anyhow!(
            "the control did not change state ({r}); it may be disabled or read-only"
        ));
    }
    Ok(r)
}

/// Focus a field and replace its contents.
///
/// The value is set through the native setter and an `input` event is fired,
/// because React and Vue keep their own copy of the value and ignore a plain
/// assignment. Then the caret is put at the end so a following `type` appends.
pub async fn fill(cdp: &Cdp, target: &str, value: &str) -> Result<String> {
    if super::frames::is_foreign_ref(target) {
        return super::frames::fill(cdp, target, value).await;
    }
    let expr = resolve_js(target)?;
    let payload = serde_json::to_string(value)?;
    let js = format!(
        r##"(() => {{
  const el = {expr};
  if (!el) return 'no-match';
  el.scrollIntoView({{block: 'center'}});
  el.focus();
  // A rich-text editor (Gmail's body, Notion, Slack) is a contenteditable div:
  // it has no `value` and the input setter throws "Illegal invocation" on it.
  // Writing textContent and firing `input` is what those editors listen for.
  if (el.isContentEditable) {{
    el.textContent = {payload};
    el.dispatchEvent(new InputEvent('input', {{bubbles: true, cancelable: true}}));
    return el.textContent;
  }}
  const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, 'value');
  if (setter && setter.set) setter.set.call(el, {payload});
  else el.value = {payload};
  el.dispatchEvent(new Event('input', {{bubbles: true}}));
  el.dispatchEvent(new Event('change', {{bubbles: true}}));
  const end = el.value.length;
  try {{ el.setSelectionRange(end, end); }} catch (e) {{}}
  return el.value;
}})()"##
    );
    let got = cdp.eval_str(&js).await?;
    if got == "no-match" {
        // A card field inside a cross-origin frame is not in this document.
        if let Ok(r) = super::frames::fill(cdp, target, value).await {
            return Ok(r);
        }
        return Err(anyhow!("nothing matches that target"));
    }
    Ok(format!("filled with {got:?}"))
}

/// Type into whatever has focus, one key event per character.
///
/// `Input.insertText` is one call and much cheaper, but it produces no
/// keydown/keyup, so autocomplete widgets and "search as you type" boxes stay
/// asleep. This sends the real events.
pub async fn type_text(cdp: &Cdp, text: &str) -> Result<String> {
    for ch in text.chars() {
        let s = ch.to_string();
        cdp.call(
            "Input.dispatchKeyEvent",
            json!({"type": "keyDown", "text": s, "unmodifiedText": s}),
        )
        .await?;
        cdp.call(
            "Input.dispatchKeyEvent",
            json!({"type": "keyUp", "text": s, "unmodifiedText": s}),
        )
        .await?;
    }
    Ok(format!("typed {} character(s)", text.chars().count()))
}

/// Press a named key: enter, tab, escape, backspace, arrows, or a single char.
pub async fn press(cdp: &Cdp, key: &str) -> Result<String> {
    let k = key.trim().to_lowercase();
    let (code, key_name, vk) = match k.as_str() {
        "enter" | "return" => ("Enter", "Enter", 13),
        "tab" => ("Tab", "Tab", 9),
        "escape" | "esc" => ("Escape", "Escape", 27),
        "backspace" => ("Backspace", "Backspace", 8),
        "delete" | "del" => ("Delete", "Delete", 46),
        "up" | "arrowup" => ("ArrowUp", "ArrowUp", 38),
        "down" | "arrowdown" => ("ArrowDown", "ArrowDown", 40),
        "left" | "arrowleft" => ("ArrowLeft", "ArrowLeft", 37),
        "right" | "arrowright" => ("ArrowRight", "ArrowRight", 39),
        "space" => ("Space", " ", 32),
        "home" => ("Home", "Home", 36),
        "end" => ("End", "End", 35),
        "pageup" => ("PageUp", "PageUp", 33),
        "pagedown" => ("PageDown", "PageDown", 34),
        other if other.chars().count() == 1 => {
            let c = other.chars().next().unwrap();
            let up = c.to_uppercase().to_string();
            return type_text(cdp, &up).await;
        }
        _ => return Err(anyhow!("unknown key {key:?}")),
    };
    cdp.call(
        "Input.dispatchKeyEvent",
        json!({"type": "keyDown", "key": key_name, "code": code,
               "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}),
    )
    .await?;
    cdp.call(
        "Input.dispatchKeyEvent",
        json!({"type": "keyUp", "key": key_name, "code": code,
               "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}),
    )
    .await?;
    Ok(format!("pressed {code}"))
}

/// Scroll the page or the element under the cursor.
pub async fn scroll(cdp: &Cdp, direction: &str, amount: i64) -> Result<String> {
    let (dx, dy) = match direction.trim().to_lowercase().as_str() {
        "down" => (0, amount),
        "up" => (0, -amount),
        "right" => (amount, 0),
        "left" => (-amount, 0),
        "top" => (0, -1_000_000),
        "bottom" => (0, 1_000_000),
        other => return Err(anyhow!("unknown direction {other:?}")),
    };
    let js = format!("window.scrollBy({dx}, {dy}); Math.round(window.scrollY)");
    let y = cdp.eval_str(&js).await?;
    Ok(format!("scrolled to y={y}"))
}

/// Wait until the page stops changing, or the deadline passes.
///
/// Polls `document.readyState` and a cheap structural signature instead of
/// sleeping a fixed second. The signature deliberately avoids `innerText`:
/// reading it forces a layout of the whole document, which on a heavy page
/// costs more than the poll interval and made every navigation feel slow.
/// A static page settles in ~80 ms and a slow one gets the full budget.
pub async fn settle(cdp: &Cdp, budget_ms: u64) -> Result<String> {
    let start = std::time::Instant::now();
    let mut last = String::new();
    let mut stable = 0;
    while start.elapsed().as_millis() < budget_ms as u128 {
        let probe = cdp
            .eval_str(
                "document.readyState + ':' + (document.body ? document.body.childElementCount : 0) \
                 + ':' + (document.body ? document.body.scrollHeight : 0) \
                 + ':' + document.images.length",
            )
            .await
            .unwrap_or_default();
        // Two identical probes are enough: the first one already reflects the
        // state after the previous interval, so a third only adds latency.
        if probe == last && !probe.is_empty() {
            stable += 1;
            if stable >= 2 {
                return Ok(format!("settled in {} ms", start.elapsed().as_millis()));
            }
        } else {
            stable = 0;
            last = probe;
        }
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    }
    Ok(format!("still busy after {budget_ms} ms"))
}
