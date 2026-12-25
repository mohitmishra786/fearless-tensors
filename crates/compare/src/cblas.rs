//! Any library with the C interface of BLAS.
#![allow(unsafe_code)]

use crate::dense;
use std::ffi::c_int;
use tensor::{TensorError, View, ViewMut, sizes};

// ANCHOR: sgemm
/// The function `cblas_sgemm`: c = beta * c + alpha * a * b
pub type Sgemm = unsafe extern "C" fn(
    order: c_int,
    transpose_a: c_int,
    transpose_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: *const f32,
    row_a: c_int,
    b: *const f32,
    row_b: c_int,
    beta: f32,
    c: *mut f32,
    row_c: c_int,
);
/// `CblasRowMajor` and `CblasNoTrans` in the header `cblas.h`
const ROWS: c_int = 101;
const AS_IT_IS: c_int = 111;
// ANCHOR_END: sgemm

// ANCHOR: matmul
/// c += a * b. No matrix may have gaps.
///
/// # Safety
/// `f` is the function `cblas_sgemm` of a BLAS library.
pub unsafe fn matmul(
    f: Sgemm,
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let [m, k, n] = sizes(&a, &b, &c)?;
    let int = |n| c_int::try_from(n).or(Err(TensorError::TooLarge));
    let (cm, ck, cn) = (int(m)?, int(k)?, int(n)?);
    let (a, b) = (dense(a)?.as_ptr(), dense(b)?.as_ptr());
    let mut c = c.reshape(&[m * n])?;
    let c = c.row_mut(&[])?.as_mut_ptr();
    if m * k * n > 0 {
        let (order, t) = (ROWS, AS_IT_IS);
        // SAFETY: the slices have m * k, k * n and m * n elements, and
        // rows of k, n and n of them. These are the sizes that we pass,
        // as numbers that fit. Nobody else can use c.
        unsafe {
            f(order, t, t, cm, cn, ck, 1.0, a, ck, b, cn, 1.0, c, cn)
        };
    }
    Ok(())
}
// ANCHOR_END: matmul
