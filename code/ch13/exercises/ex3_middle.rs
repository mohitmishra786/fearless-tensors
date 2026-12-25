//! Exercise 3. Rounding instead of cutting.
//!
//! A `bf16` is the upper half of an `f32`. The function below takes
//! these 16 bits and forgets the others, so every number moves toward
//! 0. Return the closest `bf16`. In the middle between two, take the
//! one whose last bit is 0.
//!
//! Fails with: is closer

/// The closest `bf16` for a finite number
pub fn to_bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}
