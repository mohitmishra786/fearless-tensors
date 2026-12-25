//! Exercise 1. A matrix as a list of blocks of columns.
//!
//! Fails with: the last block is missing

use tensor::{TensorError, ViewMut};

/// Views of `width` columns each. The last one can be narrower.
pub fn split_cols_mut(
    matrix: ViewMut<'_, i32>,
    width: usize,
) -> Result<Vec<ViewMut<'_, i32>>, TensorError> {
    let mut blocks = Vec::new();
    let mut rest = matrix;
    while rest.shape()[1] > width {
        let (block, right) = rest.split_at(1, width)?;
        blocks.push(block);
        rest = right;
    }
    Ok(blocks)
}
