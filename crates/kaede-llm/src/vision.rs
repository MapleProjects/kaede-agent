use anyhow::{Context, bail};
use base64::Engine;
use image::ImageFormat;
use kaede_core::protocol::ImageAttachment;
use std::io::Cursor;
use std::path::Path;

/// Load and resize an image attachment into a compact base64 data URI for vision-capable models.
pub fn encode_image_attachment(
    att: &ImageAttachment,
    max_dim: u32,
) -> anyhow::Result<String> {
    if att.source.starts_with("data:image/") {
        return Ok(att.source.clone());
    }
    let path = Path::new(&att.source);
    let raw = std::fs::read(path)
        .with_context(|| format!("failed to read image {}", path.display()))?;
    if raw.is_empty() {
        bail!("image file is empty: {}", path.display());
    }

    let img = image::load_from_memory(&raw)
        .with_context(|| format!("failed to decode image {}", path.display()))?;
    let (w, h) = (img.width(), img.height());
    let resized = if max_dim > 0 && w.max(h) > max_dim {
        img.resize(max_dim, max_dim, image::imageops::FilterType::Triangle)
    } else {
        img
    };

    let mut buf = Cursor::new(Vec::new());
    let mime = if raw.len() <= 256 * 1024 && att.mime == "image/png" && w == resized.width() {
        resized.write_to(&mut buf, ImageFormat::Png)?;
        "image/png"
    } else {
        resized
            .to_rgb8()
            .write_to(&mut buf, ImageFormat::Jpeg)?;
        "image/jpeg"
    };
    let encoded = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
    Ok(format!("data:{mime};base64,{encoded}"))
}
