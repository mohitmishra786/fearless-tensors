#[cfg_attr(feature = "starter", path = "../exercises/ex1_split.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_split.rs"
)]
mod answer;

use answer::split_cols_mut;
use tensor::Tensor;

#[test]
fn seven_columns_in_blocks_of_three() {
    let mut t = Tensor::<i32>::zeros(&[2, 7]).unwrap();
    let blocks = split_cols_mut(t.view_mut(), 3).unwrap();
    assert_eq!(blocks.len(), 3, "the last block is missing");
    for (number, block) in (1..).zip(blocks) {
        for x in block {
            *x = number;
        }
    }
    let row = [1, 1, 1, 2, 2, 2, 3];
    assert_eq!(t.as_slice(), [row, row].concat());
}

#[test]
fn an_exact_division_has_no_empty_block() {
    let mut t = Tensor::<i32>::zeros(&[2, 6]).unwrap();
    let blocks = split_cols_mut(t.view_mut(), 3).unwrap();
    let widths: Vec<_> = blocks.iter().map(|b| b.shape()[1]).collect();
    assert_eq!(widths, [3, 3]);
}

/// This test comes last in the file, since a loop without an end tells
/// less than a failed comparison.
#[test]
#[cfg(not(feature = "starter"))]
fn a_width_of_zero() {
    let mut t = Tensor::<i32>::zeros(&[2, 6]).unwrap();
    assert!(split_cols_mut(t.view_mut(), 0).is_err());
}
