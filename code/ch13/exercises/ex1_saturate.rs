//! Exercise 1. The inputs that break the instruction.
//!
//! `pair` in this chapter's library is one of the 16 results of
//! `_mm256_maddubs_epi16`. Find inputs for which it is wrong by exactly
//! 1. Then find inputs for the trick with the signs, which takes the
//! sign from `x` and gives it to `y`: numbers of type `i8` for which it
//! gives a wrong sum, although nothing saturates.
//!
//! Fails with: the instruction is right for

/// The exact sum is one more than an `i16` can hold.
pub fn one_too_many() -> ([u8; 2], [i8; 2]) {
    ([255, 0], [127, 0])
}

/// `|x| * (y with the sign of x)` is not `x * y`.
pub fn wrong_sign() -> ([i8; 2], [i8; 2]) {
    ([-127, 0], [127, 0])
}
