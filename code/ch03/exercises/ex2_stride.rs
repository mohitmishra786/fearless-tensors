//! Exercise 2. A test for functions that copy a matrix. It should accept
//! a right one and refuse every wrong one.
//!
//! Fails with: ignores the strides

use tensor::{Tensor, View, ViewMut};

pub type Copy = fn(View<'_, f32>, ViewMut<'_, f32>);

/// Does this function copy matrices?
pub fn accepts(copy: Copy) -> bool {
    let from = Tensor::from_fn(&[4, 4], |_| 1.0).unwrap();
    let mut to = Tensor::zeros(&[4, 4]).unwrap();
    copy(from.view(), to.view_mut());
    from.as_slice() == to.as_slice()
}
