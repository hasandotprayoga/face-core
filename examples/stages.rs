//! Time per pipeline stage (p50 over 30 runs).  cargo run --release --features mimalloc --example stages -- <img>...
use std::time::Instant;
use face_core::{FaceEngine, Settings, align::{align_crop, WarpMode}, resize::resize_area};

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn p50(mut f: impl FnMut()) -> f64 {
    f();
    let mut v: Vec<f64> = (0..30).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() * 1000.0 }).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[15] * 100.0).round() / 100.0
}

fn main() -> anyhow::Result<()> {
    let dir = std::env::var("MODEL_DIR").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/models").into());
    let eng = FaceEngine::new(Settings { model_dir: dir, ..Settings::from_env() })?;
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path)?;
        let img = eng.decode(&data).unwrap();
        let s = (640.0 / img.width.max(img.height) as f64).min(1.0);
        let (rw, rh) = ((img.width as f64 * s).round() as usize, (img.height as f64 * s).round() as usize);
        let small = if s < 1.0 { resize_area(&img, rw, rh) } else { img.clone() };
        let res = eng.analyze(&img).unwrap();
        let lm = res.face.landmarks();
        println!("{path} {}x{} -> {rw}x{rh}", img.width, img.height);
        println!("  decode {:6.2}  resize {:6.2}  yunet {:6.2}  align {:5.2}  embed {:6.2}  jpeg(aligned) {:5.2}  | analyze {:6.2}",
            p50(|| { eng.decode(&data).unwrap(); }),
            p50(|| { if s < 1.0 { resize_area(&img, rw, rh); } }),
            p50(|| { eng.detect_raw(&small).unwrap(); }),
            p50(|| { align_crop(&img, &lm, WarpMode::FixedPoint); }),
            p50(|| { eng.embed(&res).unwrap(); }),
            p50(|| { res.aligned.to_jpeg(90); }),
            p50(|| { eng.analyze(&img).unwrap(); }));
    }
    Ok(())
}
