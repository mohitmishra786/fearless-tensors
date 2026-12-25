//! Exercise 2. Are the elements of a layout next to each other in the
//! buffer, in the order of the index?
//!
//! Fails with: rows with gaps between them

use tensor::Layout;

pub fn is_contiguous(layout: &Layout) -> bool {
    layout.strides().last().is_none_or(|&stride| stride == 1)
}
