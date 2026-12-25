//! Exercise 3, solved. Both steps can leave the range: the
//! multiplication by 10, and the addition of the digit. Each has a
//! version that returns an `Option`, and `?` does the rest.
//!
//! `text.parse()` is almost the same function. It also accepts a plus
//! sign, which JSON does not have.

/// The number in a text that has nothing but digits
pub fn number(text: &str) -> Option<usize> {
    if text.is_empty() {
        return None;
    }
    let mut n = 0_usize;
    for digit in text.bytes() {
        if !digit.is_ascii_digit() {
            return None;
        }
        n = n.checked_mul(10)?;
        n = n.checked_add((digit - b'0') as usize)?;
    }
    Some(n)
}
