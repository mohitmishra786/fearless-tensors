//! Exercise 2, solved. The zero has to be an integer, or 0.0 would have
//! an error. Its rounding can move the largest or the smallest number
//! by half a step beyond 255 or below 0. `as u8` moves it back.

/// Write the integers to `to`, and return the scale and the zero.
pub fn quantize(x: &[f32], to: &mut [u8]) -> (f32, u8) {
    let largest = x.iter().copied().fold(0.0, f32::max);
    let smallest = x.iter().copied().fold(0.0, f32::min);
    let scale = (largest - smallest) / 255.0;
    if scale == 0.0 {
        to.fill(0);
        return (1.0, 0);
    }
    let zero = (-smallest / scale).round() as u8;
    for (to, x) in to.iter_mut().zip(x) {
        *to = (x / scale + f32::from(zero)).round() as u8;
    }
    (scale, zero)
}
