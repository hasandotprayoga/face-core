//! C ABI for face-core. See `include/face_core.h` for the contract.
//!
//! Conventions:
//! - Every function returns a status: 0 = ok, 1 = face/input error (expected, e.g. NO_FACE),
//!   2 = invalid argument or internal error. Panics never cross the boundary (status 2).
//! - Results and errors are UTF-8 JSON strings written to `*out_json`. The caller frees them
//!   with `facecore_string_free`. Errors are `{"error": {"code", "message", "status", "details"?}}`.
//! - An engine is immutable after creation and safe to use from many threads at once.

use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use face_core::{FaceEngine, FaceError, Settings, cosine_similarity, report};
use serde_json::{Value, json};

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub const FACECORE_OK: i32 = 0;
pub const FACECORE_FACE_ERROR: i32 = 1;
pub const FACECORE_INTERNAL_ERROR: i32 = 2;

/// Opaque engine handle.
pub struct FaceCoreEngine(FaceEngine);

type Outcome = Result<Value, (i32, Value)>;

fn face_err(e: FaceError) -> (i32, Value) {
    let mut v = e.to_json();
    v["error"]["status"] = json!(e.status);
    (FACECORE_FACE_ERROR, v)
}

fn internal(code: &str, msg: impl std::fmt::Display) -> (i32, Value) {
    (FACECORE_INTERNAL_ERROR, json!({"error": {"code": code, "message": msg.to_string(), "status": 500}}))
}

unsafe fn write_json(out: *mut *mut c_char, v: &Value) {
    if out.is_null() {
        return;
    }
    // serde_json never emits interior NULs.
    let s = CString::new(v.to_string()).unwrap_or_default();
    unsafe { *out = s.into_raw() };
}

/// Run `f`, turn panics into status 2, write the JSON result or error to `out`.
unsafe fn guard(out: *mut *mut c_char, f: impl FnOnce() -> Outcome) -> i32 {
    if !out.is_null() {
        unsafe { *out = ptr::null_mut() };
    }
    let r = catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
        Err(internal("INTERNAL", msg.unwrap_or_else(|| "panic".into())))
    });
    match r {
        Ok(v) => {
            unsafe { write_json(out, &v) };
            FACECORE_OK
        }
        Err((status, v)) => {
            unsafe { write_json(out, &v) };
            status
        }
    }
}

unsafe fn bytes<'a>(data: *const u8, len: usize) -> &'a [u8] {
    if data.is_null() || len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(data, len) } }
}

unsafe fn engine_ref<'a>(e: *const FaceCoreEngine) -> Result<&'a FaceEngine, (i32, Value)> {
    if e.is_null() { Err(internal("INVALID_ARGUMENT", "engine is NULL")) } else { Ok(unsafe { &(*e).0 }) }
}

/// Settings from a JSON object. Starts from the library defaults (environment is NOT read unless
/// `"from_env": true`). Unknown keys are rejected so typos do not silently fall back to defaults.
fn parse_config(v: &Value) -> Result<(Settings, bool), String> {
    let obj = match v {
        Value::Null => return Ok((Settings::default(), false)),
        Value::Object(o) => o,
        _ => return Err("config must be a JSON object".into()),
    };
    let mut s = if obj.get("from_env").and_then(Value::as_bool).unwrap_or(false) { Settings::from_env() } else { Settings::default() };
    let mut has_dir = false;
    for (k, val) in obj {
        let num = || val.as_f64().ok_or(format!("{k} must be a number"));
        let uint = || val.as_u64().ok_or(format!("{k} must be a non-negative integer"));
        match k.as_str() {
            "from_env" => {}
            "model_dir" => {
                s.model_dir = val.as_str().ok_or("model_dir must be a string")?.to_string();
                has_dir = !s.model_dir.is_empty();
            }
            "max_upload_bytes" => s.max_upload_bytes = uint()? as usize,
            "min_image_side" => s.min_image_side = uint()? as u32,
            "max_image_side" => s.max_image_side = uint()? as u32,
            "max_image_pixels" => s.max_image_pixels = uint()?,
            "det_score_threshold" => s.det_score_threshold = num()? as f32,
            "det_nms_threshold" => s.det_nms_threshold = num()? as f32,
            "min_face_px" => s.min_face_px = num()? as f32,
            "blur_threshold" => s.blur_threshold = num()?,
            "reject_blurry" => s.reject_blurry = val.as_bool().ok_or("reject_blurry must be a boolean")?,
            "match_threshold" => s.match_threshold = report::check_threshold(num()?).map_err(|e| e.message)?,
            "threads" => s.threads = (uint()? as usize).max(1),
            other => return Err(format!("unknown config key: {other}")),
        }
    }
    if !has_dir && obj.get("from_env").and_then(Value::as_bool).unwrap_or(false) {
        has_dir = std::env::var_os("MODEL_DIR").is_some();
    }
    Ok((s, has_dir))
}

/// Library version, static string (do not free).
#[unsafe(no_mangle)]
pub extern "C" fn facecore_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// 1 if the models are embedded in this build (`model_dir` may be omitted), else 0.
#[unsafe(no_mangle)]
pub extern "C" fn facecore_has_bundled_models() -> i32 {
    cfg!(feature = "bundled-models") as i32
}

/// Create an engine. `config_json` may be NULL. On success `*out_engine` is set and
/// `*out_json` holds `{"models": ..., "config": ...}`.
///
/// # Safety
/// `config_json` is NULL or a NUL-terminated string; `out_engine` is a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn facecore_engine_new(
    config_json: *const c_char,
    out_engine: *mut *mut FaceCoreEngine,
    out_json: *mut *mut c_char,
) -> i32 {
    unsafe {
        guard(out_json, || {
            if out_engine.is_null() {
                return Err(internal("INVALID_ARGUMENT", "out_engine is NULL"));
            }
            *out_engine = ptr::null_mut();
            let cfg: Value = if config_json.is_null() {
                Value::Null
            } else {
                let s = CStr::from_ptr(config_json).to_str().map_err(|e| internal("INVALID_CONFIG", e))?;
                if s.trim().is_empty() { Value::Null } else { serde_json::from_str(s).map_err(|e| internal("INVALID_CONFIG", e))? }
            };
            let (settings, has_dir) = parse_config(&cfg).map_err(|e| internal("INVALID_CONFIG", e))?;
            let config_echo = json!({
                "model_dir": if has_dir { json!(settings.model_dir) } else { Value::Null },
                "match_threshold": settings.match_threshold,
                "threads": settings.threads,
            });
            #[cfg(feature = "bundled-models")]
            let eng = if has_dir { FaceEngine::new(settings) } else { FaceEngine::bundled(settings) };
            #[cfg(not(feature = "bundled-models"))]
            let eng = if has_dir {
                FaceEngine::new(settings)
            } else {
                return Err(internal("INVALID_CONFIG", "model_dir is required (this build has no bundled models)"));
            };
            let eng = eng.map_err(|e| internal("MODEL_ERROR", format!("{e:#}")))?;
            *out_engine = Box::into_raw(Box::new(FaceCoreEngine(eng)));
            Ok(json!({"models": report::models_info(), "config": config_echo}))
        })
    }
}

/// Free an engine (NULL is ignored). No call may be running on it.
///
/// # Safety
/// `engine` comes from `facecore_engine_new` and is freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn facecore_engine_free(engine: *mut FaceCoreEngine) {
    if !engine.is_null() {
        drop(unsafe { Box::from_raw(engine) });
    }
}

/// Free a string returned through `out_json` (NULL is ignored).
///
/// # Safety
/// `s` comes from this library and is freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn facecore_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

/// Detect exactly one face. `*out_json`: image, face (box, landmarks, score), faces_detected, quality.
///
/// # Safety
/// `data` points to `len` readable bytes (or is NULL with len 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn facecore_detect(
    engine: *const FaceCoreEngine,
    data: *const u8,
    len: usize,
    out_json: *mut *mut c_char,
) -> i32 {
    unsafe {
        guard(out_json, || {
            let eng = engine_ref(engine)?;
            let img = eng.decode(bytes(data, len)).map_err(face_err)?;
            let res = eng.analyze(&img).map_err(face_err)?;
            Ok(report::face_payload(&eng.cfg, &res))
        })
    }
}

/// Detect one face and compute its embedding. The exact float32 vector (L2-normalised) is
/// written to `out_embedding`, which must hold `out_len` >= 128 floats; `*out_json` is the
/// same as `facecore_detect` plus `"dimensions"`.
///
/// # Safety
/// As `facecore_detect`; `out_embedding` points to `out_len` writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn facecore_embedding(
    engine: *const FaceCoreEngine,
    data: *const u8,
    len: usize,
    out_embedding: *mut f32,
    out_len: usize,
    out_json: *mut *mut c_char,
) -> i32 {
    unsafe {
        guard(out_json, || {
            let eng = engine_ref(engine)?;
            if out_embedding.is_null() || out_len < face_core::config::EMBEDDING_DIM {
                return Err(internal("INVALID_ARGUMENT", format!("out_embedding must hold {} floats", face_core::config::EMBEDDING_DIM)));
            }
            let (res, v) = eng.embedding_from_bytes(bytes(data, len)).map_err(face_err)?;
            std::slice::from_raw_parts_mut(out_embedding, v.len()).copy_from_slice(&v);
            let mut body = report::face_payload(&eng.cfg, &res);
            body["dimensions"] = json!(v.len());
            Ok(body)
        })
    }
}

/// Compare two images (processed in parallel). `threshold` outside [-1, 1] gives
/// INVALID_THRESHOLD; pass NaN to use the engine's `match_threshold`.
///
/// # Safety
/// As `facecore_detect`, for both buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn facecore_compare(
    engine: *const FaceCoreEngine,
    a: *const u8,
    a_len: usize,
    b: *const u8,
    b_len: usize,
    threshold: f64,
    out_json: *mut *mut c_char,
) -> i32 {
    unsafe {
        guard(out_json, || {
            let eng = engine_ref(engine)?;
            let thr = if threshold.is_nan() { eng.cfg.match_threshold } else { report::check_threshold(threshold).map_err(face_err)? };
            let (da, db) = (bytes(a, a_len), bytes(b, b_len));
            let (ra, rb) = std::thread::scope(|s| {
                let hb = s.spawn(|| eng.embedding_from_bytes(db));
                (eng.embedding_from_bytes(da), hb.join())
            });
            let (fa, ea) = ra.map_err(|e| face_err(report::tag_image(e, "a")))?;
            let rb = rb.map_err(|_| internal("INTERNAL", "worker panicked"))?;
            let (fb, eb) = rb.map_err(|e| face_err(report::tag_image(e, "b")))?;
            let score = cosine_similarity(&ea, &eb).ok_or_else(|| internal("INTERNAL", "embedding size mismatch"))?;
            Ok(report::compare_payload(&eng.cfg, &fa, &fb, score, thr))
        })
    }
}

/// Cosine similarity of two vectors of length `n`; NaN if a vector is zero or a pointer is NULL.
///
/// # Safety
/// `a` and `b` point to `n` readable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn facecore_cosine(a: *const f32, b: *const f32, n: usize) -> f64 {
    if a.is_null() || b.is_null() || n == 0 {
        return f64::NAN;
    }
    let (a, b) = unsafe { (std::slice::from_raw_parts(a, n), std::slice::from_raw_parts(b, n)) };
    cosine_similarity(a, b).unwrap_or(f64::NAN)
}
