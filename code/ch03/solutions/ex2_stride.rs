//! Exercise 2. A test for functions that copy a matrix. It should accept
//! a right one and refuse every wrong one.
//!
//! The starter has three weak points, and each one hides a bug. All
//! numbers are equal, so a mixed up index is not seen. The matrix is
//! square, so rows and columns can be exchanged. And it is a whole
//! tensor, so the strides are those of a new layout.
//!
//! Here the numbers are different, the shape is not square, and both
//! sides are views with strides of their own. A transposed source has a
//! last stride that is not 1, and the target has gaps.

use tensor::{Tensor, View, ViewMut};

pub type Copy = fn(View<'_, f32>, ViewMut<'_, f32>);

/// Does this function copy matrices?
pub fn accepts(copy: Copy) -> bool {
    let from = Tensor::from_fn(&[5, 3], |n| 1.0 + n as f32).unwrap();
    let from = from.view().transpose(0, 1).unwrap();
    let mut to = Tensor::zeros(&[3, 10]).unwrap();
    copy(from, to.view_mut().step(1, 0, 5, 2).unwrap());
    let all = to.view();
    let seen = all.step(1, 0, 5, 2).unwrap();
    let gaps = all.step(1, 1, 5, 2).unwrap();
    seen.iter().eq(from.iter()) && gaps.iter().all(|&x| x == 0.0)
}
