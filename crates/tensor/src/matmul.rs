//! Matrix products. All of them add to what `c` already contains.
#![forbid(unsafe_code)]

use crate::{TensorError, View, ViewMut};

// ANCHOR: sizes
/// The sizes m, k and n of `a` (m x k), `b` (k x n) and `c` (m x n).
pub fn sizes<T>(
    a: &View<'_, T>,
    b: &View<'_, T>,
    c: &ViewMut<'_, T>,
) -> Result<[usize; 3], TensorError> {
    let (&[m, k], &[rows, n], &[c_rows, c_columns]) =
        (a.shape(), b.shape(), c.shape())
    else {
        let all = [a.shape(), b.shape(), c.shape()].map(<[_]>::len);
        let wrong = all.into_iter().find(|&dims| dims != 2);
        return Err(TensorError::Dimensions(wrong.unwrap_or(2)));
    };
    for (expected, found) in [(k, rows), (m, c_rows), (n, c_columns)] {
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
    }
    Ok([m, k, n])
}
// ANCHOR_END: sizes

// ANCHOR: plain
/// c += a * b, straight from the definition. The other versions are
/// tested against the same definition.
pub fn matmul_plain(
    a: View<'_, f32>,
    b: View<'_, f32>,
    mut c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let [m, k, n] = sizes(&a, &b, &c)?;
    for i in 0..m {
        for j in 0..n {
            let mut sum = c[[i, j]];
            for p in 0..k {
                sum += a[[i, p]] * b[[p, j]];
            }
            c[[i, j]] = sum;
        }
    }
    Ok(())
}
// ANCHOR_END: plain

// ANCHOR: rows
/// c += a * b, a row of `b` at a time. It is fast if the rows of `b`
/// and `c` have no gaps, or the columns of `a` and `c`.
pub fn matmul_rows(
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    sizes(&a, &b, &c)?;
    if b.layout().has_rows() && c.layout().has_rows() {
        return add_rows(a, b, c);
    }
    // The transpose of a * b is the product of both transposes, in the
    // other order. Then the columns of `a` are the rows we need.
    let (a_turned, b_turned) = (a.transpose(0, 1)?, b.transpose(0, 1)?);
    let c = c.transpose(0, 1)?;
    if a_turned.layout().has_rows() && c.layout().has_rows() {
        return add_rows(b_turned, a_turned, c);
    }
    matmul_plain(a, b, c.transpose(0, 1)?)
}
// ANCHOR_END: rows

// ANCHOR: add_rows
/// The product for `b` and `c` with rows that are slices.
fn add_rows(
    a: View<'_, f32>,
    b: View<'_, f32>,
    mut c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let [m, k, _] = sizes(&a, &b, &c)?;
    for i in 0..m {
        let c_row = c.row_mut(&[i])?;
        for p in 0..k {
            let factor = a[[i, p]];
            for (c, b) in c_row.iter_mut().zip(b.row(&[p])?) {
                *c += factor * b;
            }
        }
    }
    Ok(())
}
// ANCHOR_END: add_rows
