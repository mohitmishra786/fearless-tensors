#[cfg_attr(feature = "starter", path = "../exercises/ex4_turned.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_turned.rs"
)]
mod answer;

use answer::product;
use ch06::cache::{Cache, Traced};
use std::cell::RefCell;

#[test]
fn along_the_lines() {
    let n = 128;
    let cache = RefCell::new(Cache::new(32 * 1024, 8, 64));
    let number = |k: usize| ((k * 7) % 5) as f32;
    let matrix = |start| {
        Traced::new((0..n * n).map(number).collect(), start, &cache)
    };
    let (a, bt, mut c) = (matrix(0), matrix(1 << 20), matrix(1 << 21));
    product(n, &a, &bt, &mut c);
    for i in 0..n {
        for j in 0..n {
            let sum: f32 = (0..n)
                .map(|p| number(i * n + p) * number(j * n + p))
                .sum();
            assert_eq!(c.data()[i * n + j], number(i * n + j) + sum);
        }
    }
    let each = cache.borrow().misses as f64 / n.pow(3) as f64;
    assert!(each < 0.15, "too many misses: {each} per step");
}
