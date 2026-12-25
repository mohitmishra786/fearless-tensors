//! Exercise 4, solved. The starter cuts once, and so it can only move
//! as many rows as it throws away. Here the cut moves with the row: row
//! `gone + i` is the first one of the second part, and it goes to row
//! `i` of the first part. Because each row moves to the front, it is
//! read before another row takes its place.
//!
//! The keys were turned for their old positions. In a real cache they
//! have to turn back by `gone` steps, as in exercise 3.

use tensor::{Tensor, TensorError};

/// Row 0 becomes the first of the last `keep` rows, and so on.
pub fn forget(
    cache: &mut Tensor<f32>,
    keep: usize,
) -> Result<(), TensorError> {
    let rows = cache.shape()[0];
    let gone = rows.checked_sub(keep).ok_or(TensorError::OutOfRange)?;
    if gone == 0 {
        return Ok(());
    }
    for i in 0..keep {
        let all = cache.view_mut();
        let (mut before, after) = all.split_at(0, gone + i)?;
        let row = after.view()?.row(&[0])?;
        before.row_mut(&[i])?.copy_from_slice(row);
    }
    Ok(())
}
