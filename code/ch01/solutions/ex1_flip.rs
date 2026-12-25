//! Exercise 1. A layout that runs backwards along one dimension.
//!
//! Element i of the result is element size - 1 - i of the source. Its
//! position is
//!
//!     offset + (size - 1 - i) * stride
//!   = (offset + (size - 1) * stride) + i * (-stride)
//!
//! So the stride changes its sign, and the offset moves to the old last
//! element. A common wrong answer changes only the sign. Then the first
//! step leaves the buffer at the front. An empty dimension has no last
//! element, so there the offset stays.

use tensor::{Layout, TensorError};

/// The same elements, with dimension `d` in reverse order.
pub fn flip(old: &Layout, d: usize) -> Result<Layout, TensorError> {
    let size = *old.shape().get(d).ok_or(TensorError::OutOfRange)?;
    let mut stride = old.strides().to_vec();
    let mut offset = old.offset();
    if !old.is_empty() {
        let mut last = vec![0; old.shape().len()];
        last[d] = size - 1;
        offset = old.position(&last).ok_or(TensorError::OutOfRange)?;
    }
    stride[d] = -stride[d];
    Layout::with_strides(old.shape(), &stride, offset)
}
