#[cfg_attr(feature = "starter", path = "../exercises/ex1_flip.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex1_flip.rs")]
mod answer;

use answer::flip;
use tensor::{Layout, Tensor, TensorError, View};

#[test]
fn the_first_element_is_the_old_last_one() {
    let row = Layout::contiguous(&[5]).unwrap();
    let back = flip(&row, 0).unwrap();
    assert_eq!(
        back.position(&[0]),
        Some(4),
        "the first element has to be the old last one"
    );
    assert_eq!(back.position(&[4]), Some(0));
}

#[test]
fn every_dimension_and_every_element() {
    let t = Tensor::from_fn(&[2, 3, 4], |n| n).unwrap();
    let across = t.view().transpose(0, 2).unwrap();
    for view in [t.view(), across] {
        for d in 0..3 {
            let new = flip(view.layout(), d).unwrap();
            let new = View::new(view.data(), new).unwrap();
            let size = view.shape()[d];
            let same = view.step(d, size - 1, size, -1).unwrap();
            assert!(new.iter().eq(same.iter()), "dimension {d}");
            let twice = flip(new.layout(), d).unwrap();
            assert_eq!(twice, *view.layout());
        }
    }
}

#[test]
fn unusual_arguments() {
    let empty = Layout::contiguous(&[3, 0]).unwrap();
    assert_eq!(flip(&empty, 1).unwrap().shape(), &[3, 0]);
    assert_eq!(flip(&empty, 2), Err(TensorError::OutOfRange));
}
