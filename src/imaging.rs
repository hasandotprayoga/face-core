//! Image validation and decoding, in memory only. Same validation order as the reference Python/OpenCV service:
//! size check, real type from magic bytes, resolution from the header before full decode.

use std::io::Cursor;

use image::{ImageFormat, ImageReader};

use crate::{BgrImage, FaceError, Settings};

pub fn sniff_format(data: &[u8]) -> Option<ImageFormat> {
    if data.starts_with(&[0xff, 0xd8, 0xff]) {
        Some(ImageFormat::Jpeg)
    } else if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(ImageFormat::Png)
    } else if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        Some(ImageFormat::WebP)
    } else {
        None
    }
}

/// True when no EOI marker (FF D9) follows the last SOS marker (FF DA). Entropy-coded data
/// cannot contain an unstuffed FF DA/FF D9, and an EXIF thumbnail sits before the main scan,
/// so its own EOI does not count.
fn jpeg_truncated(data: &[u8]) -> bool {
    let Some(sos) = data.windows(2).rposition(|w| w == [0xff, 0xda]) else {
        return true;
    };
    !data[sos..].windows(2).any(|w| w == [0xff, 0xd9])
}

fn corrupt(msg: &str) -> FaceError {
    FaceError::new("CORRUPT_IMAGE", msg, 422)
}

pub fn decode_image(data: &[u8], cfg: &Settings) -> Result<BgrImage, FaceError> {
    if data.is_empty() {
        return Err(FaceError::new("EMPTY_FILE", "File kosong.", 400));
    }
    if data.len() > cfg.max_upload_bytes {
        return Err(FaceError::new(
            "FILE_TOO_LARGE",
            format!("Ukuran file {} byte melebihi batas {} byte.", data.len(), cfg.max_upload_bytes),
            413,
        ));
    }
    let fmt = sniff_format(data).ok_or_else(|| {
        FaceError::new("UNSUPPORTED_TYPE", "Tipe file tidak didukung. Gunakan JPEG, PNG atau WebP.", 415)
    })?;

    // Header only: reject oversized images before allocating pixels (decompression bombs).
    let (width, height) = ImageReader::with_format(Cursor::new(data), fmt)
        .into_dimensions()
        .map_err(|_| corrupt("Gambar rusak atau tidak dapat dibaca."))?;
    let (w, h) = (width as u64, height as u64);
    if w.max(h) > cfg.max_image_side as u64 || w * h > cfg.max_image_pixels {
        return Err(FaceError::new(
            "IMAGE_TOO_LARGE",
            format!(
                "Resolusi {width}x{height} melebihi batas sisi {}px / {} piksel.",
                cfg.max_image_side, cfg.max_image_pixels
            ),
            413,
        ));
    }
    if w.min(h) < cfg.min_image_side as u64 {
        return Err(FaceError::new(
            "IMAGE_TOO_SMALL",
            format!("Resolusi {width}x{height} terlalu kecil (minimal {}px).", cfg.min_image_side),
            422,
        ));
    }

    // zune-jpeg silently pads a truncated scan with grey; Pillow (Python service) rejects it.
    if fmt == ImageFormat::Jpeg && jpeg_truncated(data) {
        return Err(corrupt("Gambar rusak atau terpotong."));
    }

    let img = if fmt == ImageFormat::Jpeg {
        decode_jpeg(data)?
    } else {
        let decoder = ImageReader::with_format(Cursor::new(data), fmt)
            .into_decoder()
            .map_err(|_| corrupt("Gambar rusak atau terpotong."))?;
        image::DynamicImage::from_decoder(decoder).map_err(|_| corrupt("Gambar rusak atau terpotong."))?
    };
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Err(corrupt("Gambar rusak atau tidak dapat didekode."));
    }
    Ok(BgrImage::from_rgb(w as usize, h as usize, rgb.as_raw()))
}

/// JPEG via `jpeg-decoder` (libjpeg-style integer IDCT and fancy upsampling): about 3x closer
/// to OpenCV's libjpeg-turbo output than zune-jpeg. EXIF orientation is applied like
/// `cv2.imdecode(IMREAD_COLOR)` does.
fn decode_jpeg(data: &[u8]) -> Result<image::DynamicImage, FaceError> {
    use jpeg_decoder::PixelFormat;
    let mut dec = jpeg_decoder::Decoder::new(Cursor::new(data));
    let px = dec.decode().map_err(|_| corrupt("Gambar rusak atau terpotong."))?;
    let info = dec.info().ok_or_else(|| corrupt("Gambar rusak atau terpotong."))?;
    let (w, h) = (info.width as u32, info.height as u32);
    let bad = || corrupt("Gambar rusak atau tidak dapat didekode.");
    let mut img = match info.pixel_format {
        PixelFormat::RGB24 => image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, px).ok_or_else(bad)?),
        PixelFormat::L8 => image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, px).ok_or_else(bad)?),
        PixelFormat::L16 => {
            let v: Vec<u16> = px.chunks_exact(2).map(|b| u16::from_be_bytes([b[0], b[1]])).collect();
            image::DynamicImage::ImageLuma16(image::ImageBuffer::from_raw(w, h, v).ok_or_else(bad)?)
        }
        PixelFormat::CMYK32 => {
            // Adobe CMYK JPEGs are stored inverted; libjpeg-turbo/OpenCV convert as R = C*K/255.
            let rgb: Vec<u8> = px
                .chunks_exact(4)
                .flat_map(|p| {
                    let k = p[3] as u32;
                    [(p[0] as u32 * k / 255) as u8, (p[1] as u32 * k / 255) as u8, (p[2] as u32 * k / 255) as u8]
                })
                .collect();
            image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, rgb).ok_or_else(bad)?)
        }
    };
    if let Some(o) = dec.exif_data().and_then(image::metadata::Orientation::from_exif_chunk) {
        img.apply_orientation(o);
    }
    Ok(img)
}
