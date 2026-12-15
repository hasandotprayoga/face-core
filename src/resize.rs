//! `cv2.resize(..., interpolation=INTER_AREA)` for downscaling 8-bit BGR images,
//! following OpenCV's `resizeArea_` / `resizeAreaFast_` so detector input matches bit-for-bit
//! as closely as possible.

use crate::BgrImage;

struct Tap {
    di: usize,
    si: usize,
    alpha: f32,
}

/// OpenCV `computeResizeAreaTab`.
fn area_tab(ssize: usize, dsize: usize, scale: f64) -> Vec<Tap> {
    let mut tab = Vec::with_capacity(ssize * 2);
    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell = scale.min(ssize as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let mut sx2 = fsx2.floor() as i64;
        sx2 = sx2.min(ssize as i64 - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            tab.push(Tap { di: dx, si: (sx1 - 1) as usize, alpha: ((sx1 as f64 - fsx1) / cell) as f32 });
        }
        for sx in sx1..sx2 {
            tab.push(Tap { di: dx, si: sx as usize, alpha: (1.0 / cell) as f32 });
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            tab.push(Tap { di: dx, si: sx2 as usize, alpha: ((fsx2 - sx2 as f64).min(1.0).min(cell) / cell) as f32 });
        }
    }
    tab
}

#[inline]
fn sat_u8(v: f32) -> u8 {
    v.round_ties_even().clamp(0.0, 255.0) as u8
}

pub fn resize_area(src: &BgrImage, dw: usize, dh: usize) -> BgrImage {
    resize_area_par(src, dw, dh, None)
}

/// As [`resize_area`], with destination rows spread over `pool` when given
/// (each output row is independent, like OpenCV's parallel `ResizeArea_Invoker`).
pub fn resize_area_par(src: &BgrImage, dw: usize, dh: usize, pool: Option<&rayon::ThreadPool>) -> BgrImage {
    let (sw, sh) = (src.width, src.height);
    if dw == sw && dh == sh {
        return src.clone();
    }
    let scale_x = 1.0 / (dw as f64 / sw as f64);
    let scale_y = 1.0 / (dh as f64 / sh as f64);
    let (ix, iy) = (scale_x.round() as i64, scale_y.round() as i64);
    if (scale_x - ix as f64).abs() < f64::EPSILON && (scale_y - iy as f64).abs() < f64::EPSILON && ix >= 1 && iy >= 1 {
        return resize_area_fast(src, dw, dh, ix as usize, iy as usize);
    }

    let xtab = area_tab(sw, dw, scale_x);
    let ytab = area_tab(sh, dh, scale_y);
    // ytab is sorted by destination row: slice it into one run of source taps per output row.
    let mut runs = vec![0..0; dh];
    let mut i = 0;
    while i < ytab.len() {
        let j = i + ytab[i..].iter().take_while(|t| t.di == ytab[i].di).count();
        runs[ytab[i].di] = i..j;
        i = j;
    }
    // Horizontal taps grouped per destination column (xtab is sorted by `di`).
    let mut xruns = vec![0..0; dw];
    let mut i = 0;
    while i < xtab.len() {
        let j = i + xtab[i..].iter().take_while(|t| t.di == xtab[i].di).count();
        xruns[xtab[i].di] = i..j;
        i = j;
    }
    let n = dw * 3;
    // Horizontal pass of one source row. Accumulates in registers from 0.0 in tap order: the
    // same sequence of fused multiply-adds as OpenCV's `buf[dx] += S[sx] * alpha` loop.
    let horiz = |si: usize, buf: &mut [f32]| {
        let row = &src.data[si * sw * 3..(si + 1) * sw * 3];
        for (dx, out) in buf.chunks_exact_mut(3).enumerate() {
            let mut acc = [0f32; 3];
            for t in &xtab[xruns[dx].clone()] {
                let s = &row[t.si * 3..t.si * 3 + 3];
                for c in 0..3 {
                    // OpenCV's wheel is built with FP contraction: the horizontal pass is a fused multiply-add.
                    acc[c] = (s[c] as f32).mul_add(t.alpha, acc[c]);
                }
            }
            out.copy_from_slice(&acc);
        }
    };
    // Vertical pass: first tap 0 + beta*buf == beta*buf, same as OpenCV's reset of `sum`.
    let vert = |taps: &[Tap], rows: &mut dyn FnMut(usize) -> *const f32, out: &mut [u8], sum: &mut [f32]| {
        sum.iter_mut().for_each(|v| *v = 0.0);
        for t in taps {
            // SAFETY: `rows` returns a pointer to a live buffer of length n for this call.
            let buf = unsafe { std::slice::from_raw_parts(rows(t.si), n) };
            for k in 0..n {
                sum[k] += t.alpha * buf[k];
            }
        }
        for k in 0..n {
            out[k] = sat_u8(sum[k]);
        }
    };
    let mut dst = BgrImage::new(dw, dh);
    match pool {
        Some(pool) => {
            use rayon::prelude::*;
            pool.install(|| {
                dst.data.par_chunks_mut(n).enumerate().for_each(|(dy, out)| {
                    let mut bufs: Vec<(usize, Vec<f32>)> = Vec::new();
                    let mut sum = vec![0f32; n];
                    let mut rows = |si: usize| -> *const f32 {
                        if let Some(b) = bufs.iter().find(|b| b.0 == si) {
                            return b.1.as_ptr();
                        }
                        let mut b = vec![0f32; n];
                        horiz(si, &mut b);
                        bufs.push((si, b));
                        bufs.last().unwrap().1.as_ptr()
                    };
                    vert(&ytab[runs[dy].clone()], &mut rows, out, &mut sum);
                })
            });
        }
        None => {
            // Neighbouring output rows share boundary source rows: keep the last few
            // horizontal rows instead of recomputing them.
            let mut cache: Vec<(usize, Vec<f32>)> = Vec::with_capacity(4);
            let mut sum = vec![0f32; n];
            for (dy, out) in dst.data.chunks_mut(n).enumerate() {
                let mut rows = |si: usize| -> *const f32 {
                    if let Some(b) = cache.iter().find(|b| b.0 == si) {
                        return b.1.as_ptr();
                    }
                    let mut b = if cache.len() >= 4 { cache.remove(0).1 } else { vec![0f32; n] };
                    horiz(si, &mut b);
                    cache.push((si, b));
                    cache.last().unwrap().1.as_ptr()
                };
                vert(&ytab[runs[dy].clone()], &mut rows, out, &mut sum);
            }
        }
    }
    dst
}

/// Integer-factor INTER_AREA: plain block average.
fn resize_area_fast(src: &BgrImage, dw: usize, dh: usize, sx: usize, sy: usize) -> BgrImage {
    let mut dst = BgrImage::new(dw, dh);
    let area = (sx * sy) as u32;
    let inv = 1.0f32 / area as f32;
    for y in 0..dh {
        for x in 0..dw {
            for c in 0..3 {
                let mut s = 0u32;
                for yy in 0..sy {
                    for xx in 0..sx {
                        s += src.data[((y * sy + yy) * src.width + x * sx + xx) * 3 + c] as u32;
                    }
                }
                dst.data[(y * dw + x) * 3 + c] = if area == 4 { ((s + 2) >> 2) as u8 } else { sat_u8(s as f32 * inv) };
            }
        }
    }
    dst
}
