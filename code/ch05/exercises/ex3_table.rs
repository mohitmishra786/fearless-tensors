//! Exercise 3. Add up the value of each byte of a text. The values are in
//! a slice, and the loop checks every index. Check once, before the loop.
//!
//! Fails with: the loop still checks

/// The sum of `values[byte]` over all bytes of `text`.
///
/// # Panics
/// If there are fewer than 256 values.
#[inline(never)]
pub fn total(text: &[u8], values: &[u32]) -> u32 {
    let mut sum = 0_u32;
    for &byte in text {
        sum = sum.wrapping_add(values[byte as usize]);
    }
    sum
}
