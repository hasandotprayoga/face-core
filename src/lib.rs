//! face-core: YuNet + SFace face verification in pure Rust (tract ONNX runtime, no OpenCV,
//! no Python). Reproduces OpenCV's `FaceDetectorYN` + `FaceRecognizerSF` pipeline (4.x) closely
//! enough that verification decisions match.
// `chunks_exact(3)` is kept on purpose: the hot loops are covered by bit-exactness tests.
#![allow(clippy::chunks_exact_to_as_chunks)]

pub mod align;
pub mod config;
pub mod detector;
pub mod engine;
pub mod error;
pub mod image;
pub mod imaging;
pub mod prelu;
pub mod recognizer;
pub mod report;
pub mod resize;

pub use config::Settings;
pub use engine::{DetectedFace, FaceEngine, FaceResult, cosine_similarity};
pub use error::FaceError;
pub use image::BgrImage;

#[cfg(feature = "bundled-models")]
pub static BUNDLED_DETECTOR: &[u8] = include_bytes!(env!("FACE_CORE_DETECTOR_PATH"));
#[cfg(feature = "bundled-models")]
pub static BUNDLED_RECOGNIZER: &[u8] = include_bytes!(env!("FACE_CORE_RECOGNIZER_PATH"));
