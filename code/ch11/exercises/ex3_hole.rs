//! Exercise 3. A wrapper with a hole.
//!
//! `Sums` is a function of an imaginary C library. It adds up each row of
//! a matrix and writes the sums to `out`. Whoever calls `sums` promises
//! only that `f` is this function. For all other arguments C may touch
//! nothing but elements of `x` and `out`, whatever they are. There are
//! two holes. Find them, and return None in these cases.
//!
//! Fails with: C would leave the slices

use std::ffi::c_int;

pub type Sums = unsafe extern "C" fn(
    x: *const f32,
    rows: c_int,
    columns: c_int,
    out: *mut f32,
);

/// # Safety
///
/// `f` reads `rows * columns` elements of `x`, writes `rows` elements of
/// `out`, and does nothing else.
pub unsafe fn sums(
    f: Sums,
    x: &[f32],
    [rows, columns]: [usize; 2],
    out: &mut [f32],
) -> Option<()> {
    if x.len() != rows.checked_mul(columns)? {
        return None;
    }
    // SAFETY: x has rows * columns elements.
    unsafe {
        f(x.as_ptr(), rows as c_int, columns as c_int, out.as_mut_ptr())
    };
    Some(())
}
