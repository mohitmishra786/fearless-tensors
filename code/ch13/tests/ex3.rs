#[cfg_attr(feature = "starter", path = "../exercises/ex3_middle.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_middle.rs"
)]
mod answer;

use tensor::half::from_bf16;
use tensor::testing::Rng;

#[test]
fn takes_the_closest() {
    let mut rng = Rng::new(4);
    for _ in 0..1000 {
        let x = 100.0 * rng.unit();
        let found = answer::to_bf16(x);
        let error = |half| (from_bf16(half) - x).abs();
        for other in [found - 1, found + 1] {
            let (y, z) = (from_bf16(other), from_bf16(found));
            assert!(
                error(found) <= error(other),
                "{y} is closer to {x} than {z}"
            );
        }
    }
}

#[test]
fn takes_the_even_one_in_the_middle() {
    // The steps between 1 and 2 are 1/128.
    let middle = |n: f32| 1.0 + (n + 0.5) / 128.0;
    for (n, expected) in [(0.0, 0), (1.0, 2), (2.0, 2), (127.0, 128)] {
        let found = from_bf16(answer::to_bf16(middle(n)));
        let expected = 1.0 + expected as f32 / 128.0;
        assert_eq!(found, expected, "{expected} is closer");
    }
}
