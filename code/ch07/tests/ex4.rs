#[cfg_attr(
    feature = "starter",
    path = "../exercises/ex4_overwrites.rs"
)]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_overwrites.rs"
)]
mod answer;

use answer::product;

#[test]
fn one_block_and_two() {
    for n in [1, 64, 65, 130] {
        // Small whole numbers, so nothing is rounded.
        let a: Vec<f32> = (0..n * n).map(|x| (x % 7) as f32).collect();
        let b: Vec<f32> =
            (0..n * n).map(|x| (x % 5 + 1) as f32).collect();
        let mut c = vec![100.0; n * n];
        product(n, &a, &b, &mut c);
        let last = n * n - 1;
        for (at, i, j) in [(0, 0, 0), (last, n - 1, n - 1)] {
            let sum = |ps: std::ops::Range<usize>| {
                ps.map(|p| a[i * n + p] * b[p * n + j]).sum::<f32>()
            };
            let left = sum((n - 1) / 64 * 64..n);
            assert!(
                n <= 64 || c[at] != left,
                "n = {n}: only the last block is left"
            );
            assert_eq!(c[at], sum(0..n), "n = {n}");
        }
    }
}
