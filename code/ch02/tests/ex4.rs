#[cfg_attr(feature = "starter", path = "../exercises/ex4_transpose.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_transpose.rs"
)]
mod answer;

use answer::transpose_in_place;
use tensor::Tensor;

#[test]
fn three_by_three() {
    let mut t = Tensor::from_fn(&[3, 3], |n| n as i32).unwrap();
    transpose_in_place(t.view_mut()).unwrap();
    assert_ne!(t[[0, 1]], 1, "nothing has changed");
    assert_eq!(t.as_slice(), [0, 3, 6, 1, 4, 7, 2, 5, 8]);
}

#[test]
fn a_block_inside_of_a_matrix() {
    let mut t = Tensor::from_fn(&[3, 4], |n| n as i32).unwrap();
    let block = t.view_mut().slice(0, 1..3).unwrap();
    let block = block.slice(1, 1..3).unwrap();
    transpose_in_place(block).unwrap();
    let expected = [0, 1, 2, 3, 4, 5, 9, 7, 8, 6, 10, 11];
    assert_eq!(t.as_slice(), expected, "nothing has changed");
}

#[test]
#[cfg(not(feature = "starter"))]
fn only_square() {
    let mut t = Tensor::<i32>::zeros(&[2, 3]).unwrap();
    assert!(transpose_in_place(t.view_mut()).is_err());
}
