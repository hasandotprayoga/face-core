//! With the `bundled-models` feature, locate the two ONNX files to embed.
//! Directory: `FACE_CORE_MODEL_DIR` (absolute, or relative to this crate), default `./models`.
use std::path::PathBuf;

const FILES: [(&str, &str); 2] = [
    ("FACE_CORE_DETECTOR_PATH", "face_detection_yunet_2023mar.onnx"),
    ("FACE_CORE_RECOGNIZER_PATH", "face_recognition_sface_2021dec.onnx"),
];

fn main() {
    println!("cargo:rerun-if-env-changed=FACE_CORE_MODEL_DIR");
    if std::env::var_os("CARGO_FEATURE_BUNDLED_MODELS").is_none() {
        return;
    }
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let dir = std::env::var_os("FACE_CORE_MODEL_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("models"));
    let dir = if dir.is_absolute() { dir } else { manifest.join(dir) };
    for (var, file) in FILES {
        let path = dir.join(file);
        if !path.is_file() {
            panic!(
                "feature `bundled-models`: {} not found.\n\
                 Read DISCLAIMER.md, run FACECORE_ACCEPT_MODEL_LICENSES=1 scripts/download_models.sh <dir> and set FACE_CORE_MODEL_DIR=<dir> (absolute path).",
                path.display()
            );
        }
        println!("cargo:rerun-if-changed={}", path.display());
        println!("cargo:rustc-env={var}={}", path.display());
    }
}
