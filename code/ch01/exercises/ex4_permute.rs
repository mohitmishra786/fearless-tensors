//! Exercise 4. All dimensions in a new order.
//!
//! Fails with: a dimension that appears twice

use tensor::{Layout, TensorError};

/// Dimension `d` of the result is dimension `order[d]` of `old`.
pub fn permute(
    old: &Layout,
    order: &[usize],
) -> Result<Layout, TensorError> {
    let (mut shape, mut stride) = (Vec::new(), Vec::new());
    for &d in order {
        let size = old.shape().get(d).ok_or(TensorError::OutOfRange)?;
        shape.push(*size);
        stride.push(old.strides()[d]);
    }
    Layout::with_strides(&shape, &stride, old.offset())
}
