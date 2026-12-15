use face_core::align::{WarpMode, similarity_transform, warp_affine};
use face_core::engine::laplacian_variance;
use face_core::resize::resize_area;
use face_core::{BgrImage, FaceEngine, Settings, cosine_similarity};

const TEMPLATE: [[f32; 2]; 5] =
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

#[test]
fn similarity_of_template_is_identity() {
    let m = similarity_transform(&TEMPLATE);
    for (got, want) in m.iter().zip([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]) {
        assert!((got - want).abs() < 2e-3, "{m:?}");
    }
}

#[test]
fn similarity_recovers_scale_rotation_translation() {
    // src = R(30deg) * 2 * template + (100, 50)  ->  transform must map src back onto the template.
    let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
    let src: [[f32; 2]; 5] = std::array::from_fn(|i| {
        let (x, y) = (TEMPLATE[i][0] as f64, TEMPLATE[i][1] as f64);
        [(2.0 * (c * x - s * y) + 100.0) as f32, (2.0 * (s * x + c * y) + 50.0) as f32]
    });
    let m = similarity_transform(&src);
    for i in 0..5 {
        let (x, y) = (src[i][0] as f64, src[i][1] as f64);
        let (u, v) = (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]);
        assert!((u - TEMPLATE[i][0] as f64).abs() < 0.05 && (v - TEMPLATE[i][1] as f64).abs() < 0.05);
    }
}

#[test]
fn identity_warp_is_lossless() {
    let mut img = BgrImage::new(20, 10);
    img.data.iter_mut().enumerate().for_each(|(i, v)| *v = (i * 7 % 251) as u8);
    for mode in [WarpMode::FixedPoint, WarpMode::Float] {
        assert_eq!(warp_affine(&img, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 20, 10, mode), img);
    }
}

#[test]
fn area_resize_by_two_averages_blocks() {
    let mut img = BgrImage::new(4, 2);
    img.data = (0..24).map(|i| (i * 10) as u8).collect();
    let r = resize_area(&img, 2, 1);
    // pixel (0,0): channel 0 = avg(0, 30, 120, 150) = 75
    assert_eq!(r.data[0], 75);
}

#[test]
fn laplacian_of_flat_image_is_zero() {
    assert_eq!(laplacian_variance(&[128; 16 * 16], 16, 16), 0.0);
}

#[test]
fn cosine() {
    assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]).unwrap() - 1.0).abs() < 1e-12);
    assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).unwrap().abs() < 1e-12);
    assert!(cosine_similarity(&[1.0], &[1.0, 2.0]).is_none());
    assert!(cosine_similarity(&[0.0], &[0.0]).is_none());
}

/// Model directory for tests: `FACE_CORE_MODEL_DIR`, else `./models` (see scripts/download_models.sh).
fn model_dir() -> String {
    std::env::var("FACE_CORE_MODEL_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/models").into())
}

fn engine() -> Option<FaceEngine> {
    let dir = &model_dir();
    std::path::Path::new(dir).join(face_core::config::RECOGNIZER_FILE).exists().then(|| {
        FaceEngine::new(Settings { model_dir: dir.into(), ..Settings::default() }).expect("load models")
    })
}

#[test]
fn input_validation_codes() {
    let Some(eng) = engine() else { return eprintln!("models missing, skipped") };
    let code = |d: &[u8]| eng.decode(d).err().map(|e| e.code);
    assert_eq!(code(b""), Some("EMPTY_FILE"));
    assert_eq!(code(b"GIF89a......"), Some("UNSUPPORTED_TYPE"));
    assert_eq!(code(&[0xff, 0xd8, 0xff, 0xe0, 0, 0]), Some("CORRUPT_IMAGE"));
    let big = vec![0u8; eng.cfg.max_upload_bytes + 1];
    assert_eq!(code(&big), Some("FILE_TOO_LARGE"));

    // A valid JPEG cut in half must be rejected, not decoded as grey.
    let mut jpeg = BgrImage::new(128, 128);
    jpeg.data.iter_mut().enumerate().for_each(|(i, v)| *v = (i % 256) as u8);
    let bytes = jpeg.to_jpeg(90);
    assert!(eng.decode(&bytes).is_ok());
    assert_eq!(code(&bytes[..bytes.len() / 2]), Some("CORRUPT_IMAGE"));
    // Too small / too large resolution
    assert_eq!(code(&BgrImage::new(32, 32).to_jpeg(90)), Some("IMAGE_TOO_SMALL"));
}

#[test]
fn blank_image_has_no_face() {
    let Some(eng) = engine() else { return eprintln!("models missing, skipped") };
    let img = eng.decode(&BgrImage::new(320, 240).to_jpeg(90)).unwrap();
    assert_eq!(eng.analyze(&img).err().map(|e| e.code), Some("NO_FACE"));
}
