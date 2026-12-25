//! Every version against the product by the definition.

use ch07::fill::{copy, extended, uninit, zeros};
use ch07::{blocked, tiles};
use tensor::testing::{Rng, check_matmul};

#[test]
fn blocks_and_tiles() {
    let mut rng = Rng::new(2);
    for n in [0, 8, 16, 24] {
        let mut random = || rng.tensor(&[n, n]).unwrap();
        let (a, b, before) = (random(), random(), random());
        for sizes in [[4, 8], [8, 5], [100, 3]] {
            let mut one = before.clone();
            let (x, y) = (a.as_slice(), b.as_slice());
            blocked(n, sizes, x, y, one.as_mut_slice());
            let mut two = before.clone();
            tiles(n, sizes, x, y, two.as_mut_slice());
            for after in [one, two] {
                let (a, b) = (a.view(), b.view());
                check_matmul(a, b, before.view(), after.view())
                    .unwrap();
            }
        }
    }
}

#[test]
fn ways_to_fill() {
    let x: Vec<f32> = (0..48).map(|n| n as f32).collect();
    let expected = zeros(&x, 16);
    assert_eq!(
        expected[..10],
        [0., 1., 2., 3., 4., 5., 6., 7., 16., 17.]
    );
    assert_eq!(expected[24], 8.0);
    assert_eq!(extended(&x, 16), expected);
    assert_eq!(uninit(&x, 16), expected);
    let mut to = vec![0.0; 48];
    copy(&x, 16, &mut to);
    assert_eq!(to, expected);
}
