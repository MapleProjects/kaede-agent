use anyhow::{Context, bail};
use base64::Engine;
use image::{DynamicImage, ImageFormat, codecs::jpeg::JpegEncoder, imageops::FilterType};
use kaede_core::protocol::ImageAttachment;
use std::io::Cursor;
use std::path::Path;

const MAX_VISION_BYTES: usize = 220 * 1024;
const DEFAULT_MAX_DIM: u32 = 1568;

/// Inspect basic metadata (width, height, byte length) of a raster image on disk.
pub fn probe_image_file(path: &Path) -> anyhow::Result<(u32, u32, usize)> {
    let raw = std::fs::read(path)
        .with_context(|| format!("failed to read image {}", path.display()))?;
    if raw.is_empty() {
        bail!("image file is empty: {}", path.display());
    }
    let img = image::load_from_memory(&raw)
        .with_context(|| format!("failed to decode image {}", path.display()))?;
    Ok((img.width(), img.height(), raw.len()))
}

/// Detect raster image MIME type via file magic bytes first, falling back to extension.
pub fn infer_image_mime(path: &Path) -> Option<&'static str> {
    if let Ok(mut file) = std::fs::File::open(path) {
        use std::io::Read;
        let mut head = [0u8; 32];
        if let Ok(n) = file.read(&mut head)
            && n >= 4
            && let Ok(fmt) = image::guess_format(&head[..n])
        {
            return match fmt {
                ImageFormat::Png => Some("image/png"),
                ImageFormat::Jpeg => Some("image/jpeg"),
                ImageFormat::WebP => Some("image/webp"),
                ImageFormat::Gif => Some("image/gif"),
                _ => None,
            };
        }
    }
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        _ => None,
    }
}

/// Decode, resize, and adaptively compress an image attachment so vision providers accept it cleanly.
pub fn encode_image_attachment(
    att: &ImageAttachment,
    max_dim: u32,
) -> anyhow::Result<String> {
    let (raw, label) = load_attachment_bytes(att)?;
    if raw.is_empty() {
        bail!("image attachment is empty: {label}");
    }

    let limit = if max_dim == 0 { DEFAULT_MAX_DIM } else { max_dim };
    let img = image::load_from_memory(&raw)
        .with_context(|| format!("failed to decode image {label}"))?;
    let (w, h) = (img.width(), img.height());

    if raw.len() <= 200 * 1024 && att.mime == "image/png" && w.max(h) <= limit {
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png)?;
        let encoded = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
        return Ok(format!("data:image/png;base64,{encoded}"));
    }

    let bytes = encode_jpeg_within_budget(&img, limit, MAX_VISION_BYTES)?;
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    Ok(format!("data:image/jpeg;base64,{encoded}"))
}

fn load_attachment_bytes(att: &ImageAttachment) -> anyhow::Result<(Vec<u8>, String)> {
    if let Some(rest) = att.source.strip_prefix("data:image/")
        && let Some((_, b64)) = rest.split_once(";base64,")
    {
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .context("invalid base64 image data URL")?;
        return Ok((raw, "inline data URL".to_string()));
    }
    let path = Path::new(&att.source);
    let raw = std::fs::read(path)
        .with_context(|| format!("failed to read image {}", path.display()))?;
    Ok((raw, path.display().to_string()))
}

fn resize_for_limit(img: &DynamicImage, limit: u32) -> DynamicImage {
    let (w, h) = (img.width(), img.height());
    if w.max(h) > limit {
        img.resize(limit, limit, FilterType::Triangle)
    } else {
        img.clone()
    }
}

fn encode_jpeg_within_budget(
    img: &DynamicImage,
    initial_max_dim: u32,
    budget_bytes: usize,
) -> anyhow::Result<Vec<u8>> {
    let passes = [
        (initial_max_dim, 84u8),
        (initial_max_dim, 68u8),
        (initial_max_dim.min(1280), 62u8),
        (initial_max_dim.min(1024), 52u8),
        (initial_max_dim.min(768), 42u8),
        (initial_max_dim.min(512), 36u8),
    ];

    let mut last = Vec::new();
    for (dim, quality) in passes {
        let candidate = resize_for_limit(img, dim.max(256));
        let rgb = candidate.to_rgb8();
        let mut buf = Cursor::new(Vec::new());
        rgb.write_with_encoder(JpegEncoder::new_with_quality(&mut buf, quality))?;
        let out = buf.into_inner();
        if out.len() <= budget_bytes {
            return Ok(out);
        }
        last = out;
    }
    Ok(last)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn oversized_high_entropy_image_shrinks_within_budget() {
        // High-entropy noise pattern defeats naive JPEG compression unless adaptively downscaled/recompressed.
        let mut img_buf: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::new(2200, 1600);
        let mut state: u32 = 0x1234_5678;
        for px in img_buf.pixels_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let r = (state >> 24) as u8;
            let g = (state >> 16) as u8;
            let b = (state >> 8) as u8;
            *px = Rgb([r, g, b]);
        }
        let mut png_bytes = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(img_buf)
            .write_to(&mut png_bytes, ImageFormat::Png)
            .unwrap();
        let data_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png_bytes.into_inner())
        );
        let uri = encode_image_attachment(
            &ImageAttachment {
                source: data_url,
                mime: "image/png".into(),
                caption: None,
                name: None,
                size: None,
            },
            1568,
        )
        .unwrap();
        let b64 = uri.split_once(";base64,").unwrap().1;
        let decoded = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
        assert!(decoded.len() <= MAX_VISION_BYTES, "got {} bytes", decoded.len());
    }

    #[test]
    fn small_png_stays_lossless() {
        let img = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(32, 32, Rgb([10, 200, 30])));
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        let data_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
        );
        let uri = encode_image_attachment(
            &ImageAttachment {
                source: data_url,
                mime: "image/png".into(),
                caption: None,
                name: None,
                size: None,
            },
            1568,
        )
        .unwrap();
        assert!(uri.starts_with("data:image/png;base64,"));
    }
}
