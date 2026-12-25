#[cfg_attr(feature = "starter", path = "../exercises/ex3_shift.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_shift.rs"
)]
mod answer;

use answer::shift;
use tensor::testing::Rng;
use tensor::{Tensor, transformer::rotate};

#[test]
fn as_if_it_had_always_been_there() {
    let mut rng = Rng::new(12);
    for (from, to) in [(0, 5), (7, 7), (3, 40), (40, 3), (1, 0)] {
        let key: Tensor<f32> = rng.tensor(&[1, 8]).unwrap();
        let at = |place| {
            let mut key =
                Tensor::from_slice(&[1, 8], key.as_slice()).unwrap();
            rotate(key.view_mut(), 8, place).unwrap();
            key
        };
        let mut moved = at(from);
        shift(moved.as_mut_slice(), from, to);
        let expected = at(to);
        for (x, y) in moved.as_slice().iter().zip(expected.as_slice()) {
            let near = (x - y).abs() < 1e-4;
            assert!(near, "{from} to {to}: not at its new place");
        }
    }
}
