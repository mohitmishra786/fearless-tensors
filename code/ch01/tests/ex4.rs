#[cfg_attr(feature = "starter", path = "../exercises/ex4_permute.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_permute.rs"
)]
mod answer;

use answer::permute;
use tensor::Layout;

#[test]
fn every_dimension_once() {
    let old = Layout::contiguous(&[2, 3, 4]).unwrap();
    let new = permute(&old, &[2, 0, 1]).unwrap();
    assert_eq!(new.shape(), &[4, 2, 3]);
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                assert_eq!(
                    new.position(&[k, i, j]),
                    old.position(&[i, j, k])
                );
            }
        }
    }
}

#[test]
fn two_dimensions_are_a_transpose() {
    let old = Layout::contiguous(&[5, 7]).unwrap();
    assert_eq!(permute(&old, &[1, 0]), old.transposed(0, 1));
}

#[test]
fn orders_that_make_no_sense() {
    let old = Layout::contiguous(&[3, 3]).unwrap();
    assert!(permute(&old, &[0, 2]).is_err(), "no such dimension");
    assert!(
        permute(&old, &[0, 0]).is_err(),
        "a dimension that appears twice"
    );
    assert!(permute(&old, &[0]).is_err(), "a dimension is missing");
}
