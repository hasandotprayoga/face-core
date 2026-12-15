//! SFace face alignment, as in OpenCV `FaceRecognizerSF::alignCrop`: a similarity transform
//! from the 5 YuNet landmarks to the ArcFace 112x112 template, then `warpAffine(INTER_LINEAR)`
//! with a constant (black) border.

use crate::BgrImage;

pub const ALIGNED_SIZE: usize = 112;

const DST: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];
// OpenCV hard-codes the template mean instead of computing it.
const DST_MEAN: [f32; 2] = [56.0262, 71.9008];

/// 2x3 matrix (row-major) mapping source landmarks onto the template (Umeyama, no reflection).
pub fn similarity_transform(src: &[[f32; 2]; 5]) -> [f64; 6] {
    let mut mean = [0f32; 2];
    for p in src {
        mean[0] += p[0];
        mean[1] += p[1];
    }
    mean[0] /= 5.0;
    mean[1] /= 5.0;
    let (mut a00, mut a01, mut a10, mut a11, mut var) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for i in 0..5 {
        let s = [src[i][0] - mean[0], src[i][1] - mean[1]];
        let d = [DST[i][0] - DST_MEAN[0], DST[i][1] - DST_MEAN[1]];
        a00 += (d[0] * s[0]) as f64;
        a01 += (d[0] * s[1]) as f64;
        a10 += (d[1] * s[0]) as f64;
        a11 += (d[1] * s[1]) as f64;
        var += (s[0] * s[0]) as f64 + (s[1] * s[1]) as f64;
    }
    let (a00, a01, a10, a11, var) = (a00 / 5.0, a01 / 5.0, a10 / 5.0, a11 / 5.0, var / 5.0);
    // For a 2x2 A, the best proper rotation is atan2(a10 - a01, a00 + a11) and
    // trace(D*S) in Umeyama equals |(a00 + a11, a10 - a01)|, whatever the sign of det(A).
    let (p, q) = (a00 + a11, a10 - a01);
    let norm = (p * p + q * q).sqrt();
    let (cos, sin) = if norm > 0.0 { (p / norm, q / norm) } else { (1.0, 0.0) };
    let scale = if var > 0.0 { norm / var } else { 0.0 };
    let (mx, my) = (mean[0] as f64, mean[1] as f64);
    let t0 = DST_MEAN[0] as f64 - scale * (cos * mx - sin * my);
    let t1 = DST_MEAN[1] as f64 - scale * (sin * mx + cos * my);
    [scale * cos, -scale * sin, t0, scale * sin, scale * cos, t1]
}

/// Which `warpAffine` arithmetic to emulate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarpMode {
    /// Classic OpenCV fixed point (1/32 px coordinates, 15-bit weights).
    FixedPoint,
    /// float32 coordinates and weights, rounded at the end (OpenCV >= 4.11 SIMD kernels).
    Float,
}

pub fn align_crop(img: &BgrImage, landmarks: &[[f32; 2]; 5], mode: WarpMode) -> BgrImage {
    let m = similarity_transform(landmarks);
    warp_affine(img, m, ALIGNED_SIZE, ALIGNED_SIZE, mode)
}

fn invert(m: [f64; 6]) -> [f64; 6] {
    let d = m[0] * m[4] - m[1] * m[3];
    let d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let (a11, a22, a12, a21) = (m[4] * d, m[0] * d, -m[1] * d, -m[3] * d);
    let b1 = -a11 * m[2] - a12 * m[5];
    let b2 = -a21 * m[2] - a22 * m[5];
    [a11, a12, b1, a21, a22, b2]
}

#[inline]
fn fetch(img: &BgrImage, x: i64, y: i64) -> [i32; 3] {
    if x < 0 || y < 0 || x >= img.width as i64 || y >= img.height as i64 {
        return [0; 3];
    }
    let p = img.px(x as usize, y as usize);
    [p[0] as i32, p[1] as i32, p[2] as i32]
}

/// Round half to even, like `cvRound` / `saturate_cast<int>(double)`.
#[inline]
fn cv_round(v: f64) -> i64 {
    v.round_ties_even() as i64
}

pub fn warp_affine(src: &BgrImage, m: [f64; 6], dw: usize, dh: usize, mode: WarpMode) -> BgrImage {
    let im = invert(m);
    let mut dst = BgrImage::new(dw, dh);
    match mode {
        WarpMode::FixedPoint => {
            const AB_BITS: i64 = 10;
            const AB_SCALE: f64 = 1024.0;
            const INTER_BITS: i64 = 5;
            const TAB: i64 = 1 << INTER_BITS;
            let round_delta = (AB_SCALE as i64) / TAB / 2;
            let adelta: Vec<i64> = (0..dw).map(|x| cv_round(im[0] * x as f64 * AB_SCALE)).collect();
            let bdelta: Vec<i64> = (0..dw).map(|x| cv_round(im[3] * x as f64 * AB_SCALE)).collect();
            for y in 0..dh {
                let x0 = cv_round((im[1] * y as f64 + im[2]) * AB_SCALE) + round_delta;
                let y0 = cv_round((im[4] * y as f64 + im[5]) * AB_SCALE) + round_delta;
                for x in 0..dw {
                    let xx = (x0 + adelta[x]) >> (AB_BITS - INTER_BITS);
                    let yy = (y0 + bdelta[x]) >> (AB_BITS - INTER_BITS);
                    let (sx, sy) = (xx >> INTER_BITS, yy >> INTER_BITS);
                    let (fx, fy) = ((xx & (TAB - 1)) as i32, (yy & (TAB - 1)) as i32);
                    // Weights are exact multiples of 1/1024 here, so the 15-bit table needs no fix-up.
                    let w00 = (32 - fy) * (32 - fx) * 32;
                    let w01 = (32 - fy) * fx * 32;
                    let w10 = fy * (32 - fx) * 32;
                    let w11 = fy * fx * 32;
                    let (p00, p01, p10, p11) =
                        (fetch(src, sx, sy), fetch(src, sx + 1, sy), fetch(src, sx, sy + 1), fetch(src, sx + 1, sy + 1));
                    let o = (y * dw + x) * 3;
                    for c in 0..3 {
                        let v = p00[c] * w00 + p01[c] * w01 + p10[c] * w10 + p11[c] * w11;
                        dst.data[o + c] = ((v + (1 << 14)) >> 15).clamp(0, 255) as u8;
                    }
                }
            }
        }
        WarpMode::Float => {
            let mf: Vec<f32> = im.iter().map(|&v| v as f32).collect();
            for y in 0..dh {
                let rx = mf[1] * y as f32 + mf[2];
                let ry = mf[4] * y as f32 + mf[5];
                for x in 0..dw {
                    let fxs = mf[0].mul_add(x as f32, rx);
                    let fys = mf[3].mul_add(x as f32, ry);
                    let (fx0, fy0) = (fxs.floor(), fys.floor());
                    let (a, b) = (fxs - fx0, fys - fy0);
                    let (sx, sy) = (fx0 as i64, fy0 as i64);
                    let (p00, p01, p10, p11) =
                        (fetch(src, sx, sy), fetch(src, sx + 1, sy), fetch(src, sx, sy + 1), fetch(src, sx + 1, sy + 1));
                    let o = (y * dw + x) * 3;
                    for c in 0..3 {
                        let top = a.mul_add(p01[c] as f32 - p00[c] as f32, p00[c] as f32);
                        let bot = a.mul_add(p11[c] as f32 - p10[c] as f32, p10[c] as f32);
                        let v = b.mul_add(bot - top, top);
                        dst.data[o + c] = v.round_ties_even().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }
    dst
}
