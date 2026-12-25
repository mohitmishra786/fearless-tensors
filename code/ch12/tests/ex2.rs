#[cfg_attr(feature = "starter", path = "../exercises/ex2_fuse.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex2_fuse.rs")]
mod answer;

use answer::{Numbers, prepare};
use tensor::testing::Rng;

#[test]
fn one_walk() {
    let mut rng = Rng::new(6);
    let data: Vec<f32> = (0..1000).map(|_| rng.unit()).collect();
    let expected: Vec<f32> =
        data.iter().map(|x| (x * 1.7 + 0.1).max(0.0)).collect();
    let mut x = Numbers { data, walks: 0 };
    let sum = prepare(&mut x, 1.7, 0.1);
    assert_eq!(x.data, expected);
    assert_eq!(sum, expected.iter().fold(0.0, |sum, x| sum + x));
    assert_eq!(x.walks, 1, "{} walks through the memory", x.walks);
}
