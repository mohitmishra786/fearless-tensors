//! Exercise 2. Numbers that are all on one side.
//!
//! The results of some functions are never negative. With a scale
//! alone, half of the 8-bit integers are not used for them. Use a `u8`
//! from 0 to 255 and a second number, the integer that stands for 0:
//!
//! ```text
//! x = (n - zero) * scale
//! ```
//!
//! Choose both from the smallest and the largest number, so that no
//! error is larger than half a step of (largest - smallest) / 255. The
//! number 0.0 must have no error at all, so 0 is always between the
//! smallest and the largest number here.
//!
//! Fails with: the error is too large

/// Write the integers to `to`, and return the scale and the zero.
pub fn quantize(x: &[f32], to: &mut [u8]) -> (f32, u8) {
    let largest = x.iter().fold(0.0, |m: f32, x| m.max(x.abs()));
    let (scale, zero) = (largest / 127.0, 128);
    for (to, x) in to.iter_mut().zip(x) {
        *to = (x / scale + f32::from(zero)).round() as u8;
    }
    (scale, zero)
}
