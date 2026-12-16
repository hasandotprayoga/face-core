//! Decode images exactly as the pipeline does and write the BGR pixels next to them, for
//! pixel-level comparison with `cv2.imdecode(..., cv2.IMREAD_COLOR)`.
//!
//!     cargo run --release --example decode_dump [--features libjpeg-turbo] -- a.jpg b.png ...
//!
//! For every input `x`, writes `x.bgr` (raw interleaved BGR, row-major) and prints
//! `x<TAB>width<TAB>height`, or `x<TAB>ERROR<TAB>code`.

use face_core::{Settings, imaging::decode_image};

fn main() {
    let cfg = Settings::default();
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path).expect("read input");
        match decode_image(&data, &cfg) {
            Ok(img) => {
                std::fs::write(format!("{path}.bgr"), &img.data).expect("write output");
                println!("{path}\t{}\t{}", img.width, img.height);
            }
            Err(e) => println!("{path}\tERROR\t{}", e.code),
        }
    }
}
