//! The products of the chapter against the plain one.

use ch10::{scoped, with_rayon};
use std::sync::Mutex;
use tensor::testing::Rng;
use tensor::{Packed, Tensor, TensorError, View, ViewMut};

fn check(
    [m, k, n]: [usize; 3],
    f: impl Fn(
        View<'_, f32>,
        View<'_, f32>,
        ViewMut<'_, f32>,
    ) -> Result<(), TensorError>,
) {
    let mut rng = Rng::new(3);
    let a = rng.tensor(&[m, k]).unwrap();
    let b = rng.tensor(&[k, n]).unwrap();
    let mut one = Tensor::zeros(&[m, n]).unwrap();
    let mut all = Tensor::zeros(&[m, n]).unwrap();
    Packed::new().matmul(a.view(), b.view(), one.view_mut()).unwrap();
    f(a.view(), b.view(), all.view_mut()).unwrap();
    assert_eq!(one.as_slice(), all.as_slice());
}

#[test]
fn same_result() {
    for threads in 1..5 {
        for size in [[1, 1, 1], [3, 7, 20], [50, 40, 30], [0, 3, 3]] {
            check(size, |a, b, c| {
                let mut own: Vec<_> =
                    (0..threads).map(|_| Packed::new()).collect();
                scoped(&mut own, a, b, c)
            });
            check(size, |a, b, c| {
                let own: Vec<_> = (0..threads)
                    .map(|_| Mutex::new(Packed::new()))
                    .collect();
                with_rayon(&own, a, b, c)
            });
        }
    }
}
