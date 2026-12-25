//! Exercise 1, solved. The sum has to be 32768. With 254 * 127 = 32258
//! as the first product, 510 = 255 * 2 is left for the second one.
//!
//! The trick has no problem with -128 in `x`, since 128 is a `u8`. In
//! `y`, the opposite of -128 would be 128, which is not an `i8`. The
//! instruction leaves it at -128, so the product has the wrong sign.

/// The exact sum is one more than an `i16` can hold.
pub fn one_too_many() -> ([u8; 2], [i8; 2]) {
    ([254, 255], [127, 2])
}

/// `|x| * (y with the sign of x)` is not `x * y`.
pub fn wrong_sign() -> ([i8; 2], [i8; 2]) {
    ([-1, 0], [-128, 0])
}
