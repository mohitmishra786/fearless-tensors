//! Exercise 3. Add up the value of each byte of a text. The values are in
//! a slice, and the loop checks every index. Check once, before the loop.
//!
//! `first_chunk` looks at the length once and returns an array. From then
//! on the number 256 is part of the type. A `u8` is never larger than
//! 255, so the compiler can prove that every index is inside.
//!
//! `assert!(values.len() >= 256)` works as well: the compiler remembers
//! what the assertion has shown. The array has the advantage that you can
//! hand it to another function and the knowledge goes with it.

/// The sum of `values[byte]` over all bytes of `text`.
///
/// # Panics
/// If there are fewer than 256 values.
#[inline(never)]
pub fn total(text: &[u8], values: &[u32]) -> u32 {
    let values: &[u32; 256] =
        values.first_chunk().expect("a value for each byte");
    let mut sum = 0_u32;
    for &byte in text {
        sum = sum.wrapping_add(values[byte as usize]);
    }
    sum
}
