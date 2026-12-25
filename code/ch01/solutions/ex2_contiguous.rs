//! Exercise 2. Are the elements of a layout next to each other in the
//! buffer, in the order of the index?
//!
//! Go from the last dimension to the first. The stride of each one has to
//! be the number of elements in all dimensions behind it. Two cases need
//! care. A dimension of size 1 has only the index 0, so its stride is
//! never used and may be anything. And without elements there is nothing
//! that could be apart.
//!
//! A common wrong answer compares with the strides of a new layout. It
//! refuses a single row that was cut out of a wide matrix.

use tensor::Layout;

pub fn is_contiguous(layout: &Layout) -> bool {
    let mut expected = 1;
    for (&size, &stride) in
        layout.shape().iter().zip(layout.strides()).rev()
    {
        if size > 1 && stride != expected {
            return layout.is_empty();
        }
        expected *= size as isize;
    }
    true
}
