//! Exercise 4. A cache that forgets.
//!
//! When the cache is full, the oldest rows have to go. Move the last
//! `keep` rows of a matrix to its beginning, and leave the order as it
//! is. Do it without a second matrix. The two ranges can overlap if
//! more than half of the rows stay.
//!
//! Fails with: a row is lost

use tensor::{Tensor, TensorError};

/// Row 0 becomes the first of the last `keep` rows, and so on.
pub fn forget(
    cache: &mut Tensor<f32>,
    keep: usize,
) -> Result<(), TensorError> {
    let rows = cache.shape()[0];
    let gone = rows.checked_sub(keep).ok_or(TensorError::OutOfRange)?;
    let (mut old, new) = cache.view_mut().split_at(0, gone)?;
    let new = new.view()?;
    for i in 0..keep.min(gone) {
        old.row_mut(&[i])?.copy_from_slice(new.row(&[i])?);
    }
    Ok(())
}
