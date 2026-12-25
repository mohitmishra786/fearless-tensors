//! Exercise 3. A wrapper with a hole.
//!
//! The first hole is `out`. The proof did not mention it, and its length
//! was never compared with the number of rows.
//!
//! The second one is `as`. A matrix with 2^32 + 1 rows and no columns has
//! no elements, so it is easy to make, and `as` turns its rows into 1.
//! With 2^31 rows the number becomes negative. `try_from` refuses both.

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
    if x.len() != rows.checked_mul(columns)? || out.len() != rows {
        return None;
    }
    let rows = c_int::try_from(rows).ok()?;
    let columns = c_int::try_from(columns).ok()?;
    // SAFETY: x has rows * columns elements and out has one for each row.
    // Both numbers fit into the type of C. The caller vouches for f.
    unsafe { f(x.as_ptr(), rows, columns, out.as_mut_ptr()) };
    Some(())
}
