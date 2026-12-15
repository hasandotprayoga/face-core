//! The optimised INTER_AREA resize must match the straightforward version bit for bit.
use face_core::BgrImage;
use face_core::resize::{resize_area, resize_area_par};

struct Tap { di: usize, si: usize, alpha: f32 }

fn area_tab(ssize: usize, dsize: usize, scale: f64) -> Vec<Tap> {
    let mut tab = Vec::new();
    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell = scale.min(ssize as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let mut sx2 = fsx2.floor() as i64;
        sx2 = sx2.min(ssize as i64 - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 { tab.push(Tap { di: dx, si: (sx1 - 1) as usize, alpha: ((sx1 as f64 - fsx1) / cell) as f32 }); }
        for sx in sx1..sx2 { tab.push(Tap { di: dx, si: sx as usize, alpha: (1.0 / cell) as f32 }); }
        if fsx2 - sx2 as f64 > 1e-3 { tab.push(Tap { di: dx, si: sx2 as usize, alpha: ((fsx2 - sx2 as f64).min(1.0).min(cell) / cell) as f32 }); }
    }
    tab
}

/// The previous (unoptimised) implementation, kept as the reference.
fn reference(src: &BgrImage, dw: usize, dh: usize) -> BgrImage {
    let (sw, sh) = (src.width, src.height);
    let xtab = area_tab(sw, dw, 1.0 / (dw as f64 / sw as f64));
    let ytab = area_tab(sh, dh, 1.0 / (dh as f64 / sh as f64));
    let n = dw * 3;
    let mut dst = BgrImage::new(dw, dh);
    for dy in 0..dh {
        let mut sum = vec![0f32; n];
        for t in ytab.iter().filter(|t| t.di == dy) {
            let row = &src.data[t.si * sw * 3..(t.si + 1) * sw * 3];
            let mut buf = vec![0f32; n];
            for x in &xtab {
                for c in 0..3 {
                    buf[x.di * 3 + c] = (row[x.si * 3 + c] as f32).mul_add(x.alpha, buf[x.di * 3 + c]);
                }
            }
            for k in 0..n { sum[k] += t.alpha * buf[k]; }
        }
        for k in 0..n { dst.data[dy * n + k] = sum[k].round_ties_even().clamp(0.0, 255.0) as u8; }
    }
    dst
}

#[test]
fn optimised_resize_is_bit_identical() {
    let mut seed = 7u64;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    for (sw, sh, dw, dh) in [(1300, 900, 640, 443), (1280, 853, 640, 427), (1280, 1599, 512, 640), (997, 611, 320, 196), (300, 200, 299, 133)] {
        let mut img = BgrImage::new(sw, sh);
        img.data.iter_mut().for_each(|v| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (seed >> 56) as u8;
        });
        let want = reference(&img, dw, dh);
        assert_eq!(resize_area(&img, dw, dh), want, "{sw}x{sh}->{dw}x{dh}");
        assert_eq!(resize_area_par(&img, dw, dh, Some(&pool)), want, "par {sw}x{sh}->{dw}x{dh}");
    }
}
