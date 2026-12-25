//! Exercise 1. The differences between neighbours, without a single
//! path to a panic and without `unsafe`.
//!
//! `array_windows` gives pairs whose length is part of the type, so the
//! indices 0 and 1 are known to be inside. `zip` stops at the shorter of
//! its two sides, and that is exactly "as often as both allow". No index
//! is left that could be wrong.
//!
//! A common wrong answer keeps the index and adds an assertion before
//! the loop. That removes the checks, but the assertion is a panic, too.

/// y[i] = x[i + 1] - x[i], as often as both slices allow.
#[inline(never)]
pub fn differences(x: &[f32], y: &mut [f32]) {
    for (y, [left, right]) in y.iter_mut().zip(x.array_windows()) {
        *y = right - left;
    }
}
