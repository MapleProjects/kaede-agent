//! Screenshots that fit in a chat message.
//!
//! A full-page PNG of a modern site is 2-6 MB, which overflows the attachment
//! budget and comes back as a file the model cannot open. Every capture here is
//! scaled down to a readable width and re-encoded, so the path that is returned
//! is always usable.

use anyhow::{Context, Result, anyhow};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use image::{ImageFormat, imageops::FilterType};
use serde_json::json;
use std::io::Cursor;
use std::path::PathBuf;

use super::cdp::Cdp;

/// Width a capture is scaled to. 900 px keeps body text legible on a phone
/// screen and lands around 150-250 KB for a typical page.
pub const SHOT_WIDTH: u32 = 900;

/// Hard ceiling for an encoded capture. Chat attachments above ~1 MB are
/// rejected or silently dropped, so the image is downscaled until it fits.
const MAX_BYTES: usize = 900 * 1024;

/// Tallest a full-page capture may be. Beyond this the image is a strip that
/// costs tokens without being readable; the agent scrolls instead.
const MAX_HEIGHT: u32 = 2600;

pub fn shot_path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("kaede-web");
    std::fs::create_dir_all(&dir).ok();
    let safe: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    dir.join(format!("{safe}.png"))
}

/// Capture the viewport, or the whole page when `full` is set.
pub async fn capture(cdp: &Cdp, path: &PathBuf, full: bool, width: u32) -> Result<String> {
    let params = if full {
        // Measuring a page that is still loading gives the viewport height and
        // a capture that looks like a viewport shot. Settle first, then measure.
        super::page::settle(cdp, 6000).await.ok();
        let h = cdp
            .eval_str(
                "Math.max(document.body ? document.body.scrollHeight : 0, \
                 document.documentElement.scrollHeight, \
                 document.documentElement.offsetHeight, innerHeight)",
            )
            .await
            .unwrap_or_else(|_| "900".into());
        // Cap the height rather than the width: a 284 px wide strip of a long
        // article is unreadable, while the first 2600 px of it is useful.
        let h: u32 = h.trim().parse().unwrap_or(900).clamp(200, MAX_HEIGHT);
        // `captureBeyondViewport` with a clip is the documented way to do this
        // and it is broken on current Chrome: the page is painted again for
        // every viewport-height slice, so a long article comes back with its
        // first screen repeated. Growing the viewport instead makes the page
        // lay out once at the real height, which is what a person sees when
        // they zoom out.
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            json!({"width": width, "height": h, "deviceScaleFactor": 1, "mobile": false}),
        )
        .await?;
        super::page::settle(cdp, 3000).await.ok();
        json!({"format": "png"})
    } else {
        json!({"format": "png"})
    };
    let r = cdp.call("Page.captureScreenshot", params).await?;
    if full {
        // Put the viewport back, or every later capture and every click
        // coordinate is computed against a 2600 px tall window.
        cdp.call("Emulation.clearDeviceMetricsOverride", json!({}))
            .await
            .ok();
    }
    let data = r
        .get("data")
        .and_then(|d| d.as_str())
        .ok_or_else(|| anyhow!("the browser returned no image data"))?;
    let raw = B64.decode(data).context("the screenshot was not valid base64")?;

    let img = image::load_from_memory(&raw).context("the screenshot was not a readable image")?;

    // A full-page capture of a long article is 4 MB as PNG, which is exactly
    // the file the model cannot open. Shrinking the width fixes the size but
    // makes the text unreadable, so the fallback is JPEG at full width: same
    // pixels, a tenth of the bytes.
    let scaled = if img.width() > SHOT_WIDTH {
        let ratio = SHOT_WIDTH as f32 / img.width() as f32;
        let h = (img.height() as f32 * ratio).round().max(1.0) as u32;
        img.resize_exact(SHOT_WIDTH, h, FilterType::Triangle)
    } else {
        img
    };

    let mut buf = Cursor::new(Vec::new());
    scaled.write_to(&mut buf, ImageFormat::Png)?;
    let mut encoded = buf.into_inner();
    let mut ext = "png";

    if encoded.len() > MAX_BYTES {
        let mut jpeg = Cursor::new(Vec::new());
        let rgb = scaled.to_rgb8();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 82)
            .encode_image(&rgb)
            .context("cannot encode the capture as JPEG")?;
        let candidate = jpeg.into_inner();
        if candidate.len() < encoded.len() {
            encoded = candidate;
            ext = "jpg";
        }
    }

    // Last resort for a genuinely enormous page: halve until it fits.
    let mut final_img = scaled;
    while encoded.len() > MAX_BYTES && final_img.width() > 360 {
        let w = final_img.width() / 2;
        let h = (final_img.height() as f32 * (w as f32 / final_img.width() as f32)) as u32;
        final_img = final_img.resize_exact(w, h.max(1), FilterType::Triangle);
        let mut jpeg = Cursor::new(Vec::new());
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 80)
            .encode_image(&final_img.to_rgb8())?;
        encoded = jpeg.into_inner();
        ext = "jpg";
    }

    let path = if ext == "png" {
        path.clone()
    } else {
        path.with_extension("jpg")
    };
    std::fs::write(&path, &encoded)?;
    let kb = encoded.len() / 1024;
    Ok(format!(
        "{} ({}x{}, {} KB)",
        path.display(),
        final_img.width(),
        final_img.height(),
        kb
    ))
}

/// Capture one element, clipped to its box.
///
/// Useful when the page is a wall of ads and only one panel matters: the clip
/// keeps the image small and the text readable without scrolling.
pub async fn capture_el(cdp: &Cdp, path: &PathBuf, selector: &str, width: u32) -> Result<String> {
    let sel = serde_json::to_string(selector)?;
    let js = format!(
        "(() => {{ const el = document.querySelector({sel}); \
          if (!el) return 'no-match'; \
          el.scrollIntoView({{block: 'center'}}); \
          const r = el.getBoundingClientRect(); \
          return JSON.stringify({{x: r.x + scrollX, y: r.y + scrollY, \
                                  width: r.width, height: r.height}}); }})()"
    );
    let raw = cdp.eval_str(&js).await?;
    if raw.trim() == "no-match" {
        return Err(anyhow!("no element matches {selector}"));
    }
    let box_: serde_json::Value = serde_json::from_str(&raw).context("cannot measure the element")?;
    let clip = json!({
        "x": box_.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0),
        "y": box_.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0),
        "width": box_.get("width").and_then(|v| v.as_f64()).unwrap_or(600.0).max(1.0),
        "height": box_.get("height").and_then(|v| v.as_f64()).unwrap_or(400.0).max(1.0),
        "scale": 1,
    });
    let r = cdp
        .call(
            "Page.captureScreenshot",
            json!({"format": "png", "clip": clip, "captureBeyondViewport": true}),
        )
        .await?;
    let data = r
        .get("data")
        .and_then(|d| d.as_str())
        .ok_or_else(|| anyhow!("the browser returned no image data"))?;
    let raw = B64.decode(data).context("the screenshot was not valid base64")?;
    let img = image::load_from_memory(&raw).context("the screenshot was not a readable image")?;
    let scaled = if img.width() > width {
        let ratio = width as f32 / img.width() as f32;
        let h = (img.height() as f32 * ratio).round().max(1.0) as u32;
        img.resize_exact(width, h, FilterType::Triangle)
    } else {
        img
    };
    let mut buf = Cursor::new(Vec::new());
    scaled.write_to(&mut buf, ImageFormat::Png)?;
    let encoded = buf.into_inner();
    std::fs::write(path, &encoded)?;
    Ok(format!(
        "{} ({}x{}, {} KB)",
        path.display(),
        scaled.width(),
        scaled.height(),
        encoded.len() / 1024
    ))
}
