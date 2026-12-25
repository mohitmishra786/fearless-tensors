//! Exercise 3, solved. Two turns after each other are one turn by the
//! sum of their angles. So the key has to turn by the difference, and
//! the difference can be negative. `to - from` with the type `usize`
//! would panic then, so the subtraction happens in `f32`.
//!
//! Programs use this when a long text has to lose its beginning: the
//! keys that stay move to lower positions, and need no new product.

/// Move a key from one position to another.
pub fn shift(key: &mut [f32], from: usize, to: usize) {
    let head = key.len();
    let (pairs, _) = key.as_chunks_mut::<2>();
    for (i, [a, b]) in pairs.iter_mut().enumerate() {
        let speed = 1.0 / 10000_f32.powf((2 * i) as f32 / head as f32);
        let steps = to as f32 - from as f32;
        let (sin, cos) = (steps * speed).sin_cos();
        (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
    }
}
