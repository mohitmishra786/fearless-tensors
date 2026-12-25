//! `faer`, a linear algebra library in Rust.
#![forbid(unsafe_code)]

use crate::dense;
use faer::linalg::matmul::matmul as product;
use faer::{Accum, MatMut, MatRef, Par};
use tensor::{TensorError, View, ViewMut, sizes};

// ANCHOR: matmul
/// c += a * b. No matrix may have gaps.
pub fn matmul(
    threads: usize,
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let [m, k, n] = sizes(&a, &b, &c)?;
    let a = MatRef::from_row_major_slice(dense(a)?, m, k);
    let b = MatRef::from_row_major_slice(dense(b)?, k, n);
    let mut c = c.reshape(&[m * n])?;
    let c = MatMut::from_row_major_slice_mut(c.row_mut(&[])?, m, n);
    let par = if threads == 1 { Par::Seq } else { Par::rayon(threads) };
    product(c, Accum::Add, a, b, 1.0, par);
    Ok(())
}
// ANCHOR_END: matmul
