//! Exercise 1. A layout that runs backwards along one dimension.
//!
//! Fails with: the first element has to be the old last one

use tensor::{Layout, TensorError};

/// The same elements, with dimension `d` in reverse order.
pub fn flip(old: &Layout, d: usize) -> Result<Layout, TensorError> {
    let mut stride = old.strides().to_vec();
    let step = stride.get_mut(d).ok_or(TensorError::OutOfRange)?;
    *step = step.abs();
    Layout::with_strides(old.shape(), &stride, old.offset())
}
