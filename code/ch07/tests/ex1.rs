#[cfg_attr(feature = "starter", path = "../exercises/ex1_turned.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_turned.rs"
)]
mod answer;

use answer::pack_turned;
use tensor::{Tensor, pack};

#[test]
fn same_as_the_library() {
    for (rows, columns, width) in
        [(4, 3, 4), (5, 7, 4), (1, 6, 2), (9, 1, 8)]
    {
        let x = Tensor::from_fn(&[rows, columns], |n| 1.0 + n as f32);
        let x = x.unwrap();
        let mut expected = Vec::new();
        let turned = x.view().transpose(0, 1).unwrap();
        pack(turned, width, &mut expected).unwrap();
        assert_eq!(
            pack_turned(x.as_slice(), columns, width),
            expected,
            "the panel needs a row of the transpose"
        );
    }
}
