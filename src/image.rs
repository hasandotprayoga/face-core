//! Minimal 8-bit BGR image (HWC, interleaved), the same layout OpenCV uses.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BgrImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl BgrImage {
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height, data: vec![0; width * height * 3] }
    }

    #[inline]
    pub fn px(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.width + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    pub fn from_rgb(width: usize, height: usize, rgb: &[u8]) -> Self {
        let mut data = rgb.to_vec();
        for p in data.chunks_exact_mut(3) {
            p.swap(0, 2);
        }
        Self { width, height, data }
    }

    pub fn to_rgb(&self) -> Vec<u8> {
        let mut out = self.data.clone();
        for p in out.chunks_exact_mut(3) {
            p.swap(0, 2);
        }
        out
    }

    /// `cv2.cvtColor(img, COLOR_BGR2GRAY)` for 8U, including OpenCV's 14-bit fixed-point rounding.
    pub fn to_gray(&self) -> Vec<u8> {
        self.data
            .chunks_exact(3)
            .map(|p| ((p[0] as u32 * 1868 + p[1] as u32 * 9617 + p[2] as u32 * 4899 + (1 << 13)) >> 14) as u8)
            .collect()
    }

    /// Encode as JPEG (quality 0-100).
    pub fn to_jpeg(&self, quality: u8) -> Vec<u8> {
        let mut buf = Vec::new();
        let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, quality);
        let _ = image::ImageEncoder::write_image(
            enc,
            &self.to_rgb(),
            self.width as u32,
            self.height as u32,
            image::ExtendedColorType::Rgb8,
        );
        buf
    }
}
