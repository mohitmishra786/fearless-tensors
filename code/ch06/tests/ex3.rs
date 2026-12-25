#[cfg_attr(
    feature = "starter",
    path = "../exercises/ex3_column_sums.rs"
)]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_column_sums.rs"
)]
mod answer;

use answer::column_sums;
use ch06::cache::{Cache, Traced};
use std::cell::RefCell;

#[test]
fn one_miss_for_each_line() {
    let cache = RefCell::new(Cache::new(32 * 1024, 8, 64));
    let (rows, columns) = (600, 256);
    let data = (0..rows * columns).map(|n| (n % 7) as f32).collect();
    let x = Traced::new(data, 0, &cache);
    let mut sums = vec![0.0; columns];
    column_sums(columns, &x, &mut sums);
    for (j, sum) in sums.iter().enumerate() {
        let expected: f32 = x.data()[j..].iter().step_by(columns).sum();
        assert_eq!(*sum, expected, "column {j}");
    }
    let (misses, lines) = (cache.borrow().misses, rows * columns / 16);
    assert_eq!(misses, lines as u64, "too many misses");
}
