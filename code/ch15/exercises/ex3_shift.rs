//! Exercise 3. Turning back.
//!
//! `key` was turned by `rotate` for position `from`, with one head. The
//! original numbers are gone. Turn the key so that it stands at
//! position `to`, which may be before or after `from`.
//!
//! Fails with: not at its new place

/// Move a key from one position to another.
pub fn shift(key: &mut [f32], from: usize, to: usize) {
    let head = key.len();
    let (pairs, _) = key.as_chunks_mut::<2>();
    for (i, [a, b]) in pairs.iter_mut().enumerate() {
        let speed = 1.0 / 10000_f32.powf((2 * i) as f32 / head as f32);
        // TODO: this turns by the angle of `to`, although the key has
        // turned already.
        let _ = from;
        let (sin, cos) = (to as f32 * speed).sin_cos();
        (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
    }
}
