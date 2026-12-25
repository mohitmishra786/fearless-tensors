//! `matrixmultiply`, the crate behind the products of `ndarray`.
#![allow(unsafe_code)]

use crate::dense;
use matrixmultiply::sgemm;
use tensor::{TensorError, View, ViewMut, sizes};

// ANCHOR: matmul
/// c += a * b. No matrix may have gaps. The variable
/// `MATMUL_NUM_THREADS` sets the number of threads.
pub fn matmul(
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let [m, k, n] = sizes(&a, &b, &c)?;
    let (a, b) = (dense(a)?.as_ptr(), dense(b)?.as_ptr());
    let mut c = c.reshape(&[m * n])?;
    let c = c.row_mut(&[])?.as_mut_ptr();
    // The distance to the next row, and to the next column
    let (row_a, row_bc) = (k as isize, n as isize);
    // SAFETY: the slices have m * k, k * n and m * n elements. With
    // these distances, sgemm reaches these and no others, and each
    // element of c once. Nobody else can use c.
    unsafe {
        sgemm(
            m, k, n, 1.0, a, row_a, 1, b, row_bc, 1, 1.0, c, row_bc, 1,
        )
    };
    Ok(())
}
// ANCHOR_END: matmul
