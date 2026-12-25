//! Exercise 3. A number with too many digits.
//!
//! This function reads a decimal number from the header of a file. For
//! some texts its result is another number than the one in the text.
//! Return `None` for everything that is not a `usize`, and for a text
//! without any digit.
//!
//! Fails with: became

/// The number in a text that has nothing but digits
pub fn number(text: &str) -> Option<usize> {
    let mut n = 0_usize;
    for digit in text.bytes() {
        if !digit.is_ascii_digit() {
            return None;
        }
        n = n.wrapping_mul(10).wrapping_add((digit - b'0') as usize);
    }
    Some(n)
}
