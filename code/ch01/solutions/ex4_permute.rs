//! Exercise 4. All dimensions in a new order.
//!
//! The sizes and the strides move together, and the offset stays. The
//! work is in the check: `order` has to name every dimension once. If it
//! has the right length and names none twice, then it names all of them.
//!
//! The starter accepts [0, 0]. For a matrix of 3 x 3 this gives the
//! strides 3 and 3. The last position is then 2 * 3 + 2 * 3 = 12, in a
//! buffer of 9 elements, and some elements are reached twice.

use tensor::{Layout, TensorError};

/// Dimension `d` of the result is dimension `order[d]` of `old`.
pub fn permute(
    old: &Layout,
    order: &[usize],
) -> Result<Layout, TensorError> {
    if order.len() != old.shape().len() {
        return Err(TensorError::Dimensions(order.len()));
    }
    let (mut shape, mut stride) = (Vec::new(), Vec::new());
    for (n, &d) in order.iter().enumerate() {
        let size = old.shape().get(d).ok_or(TensorError::OutOfRange)?;
        if order[..n].contains(&d) {
            return Err(TensorError::OutOfRange);
        }
        shape.push(*size);
        stride.push(old.strides()[d]);
    }
    Layout::with_strides(&shape, &stride, old.offset())
}
