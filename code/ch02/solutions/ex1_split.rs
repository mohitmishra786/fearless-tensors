//! Exercise 1. A matrix as a list of blocks of columns.
//!
//! `split_at` takes the view by value and returns two. One goes into
//! the list and the other one becomes the rest, so there is never a
//! second view of the same column. No `unsafe` is needed, because the
//! proof is inside of `split_at`.
//!
//! What remains after the loop is a block too. The common mistakes are
//! to forget it, and to accept a width of 0: then the rest never gets
//! smaller, and the loop does not end.

use tensor::{TensorError, ViewMut};

/// Views of `width` columns each. The last one can be narrower.
pub fn split_cols_mut(
    matrix: ViewMut<'_, i32>,
    width: usize,
) -> Result<Vec<ViewMut<'_, i32>>, TensorError> {
    if matrix.shape().len() != 2 {
        return Err(TensorError::Dimensions(matrix.shape().len()));
    }
    if width == 0 {
        return Err(TensorError::OutOfRange);
    }
    let mut blocks = Vec::new();
    let mut rest = matrix;
    while rest.shape()[1] > width {
        let (block, right) = rest.split_at(1, width)?;
        blocks.push(block);
        rest = right;
    }
    if rest.shape()[1] > 0 {
        blocks.push(rest);
    }
    Ok(blocks)
}
