#[cfg_attr(feature = "starter", path = "../exercises/ex4_forget.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_forget.rs"
)]
mod answer;

use answer::forget;
use tensor::{Tensor, TensorError};

#[test]
fn the_last_rows_stay() {
    for keep in [0, 1, 3, 4, 5, 7, 8] {
        let mut cache = Tensor::from_fn(&[8, 2], |i| i as f32).unwrap();
        forget(&mut cache, keep).unwrap();
        for i in 0..keep {
            let row = cache.view().row(&[i]).unwrap()[0] as usize / 2;
            assert_eq!(row, 8 - keep + i, "a row is lost: keep {keep}");
        }
    }
}

#[test]
fn more_than_there_are() {
    let mut cache: Tensor<f32> = Tensor::zeros(&[8, 2]).unwrap();
    assert_eq!(forget(&mut cache, 9), Err(TensorError::OutOfRange));
}
