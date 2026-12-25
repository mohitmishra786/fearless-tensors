#[cfg_attr(feature = "starter", path = "../exercises/ex3_pairs.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_pairs.rs"
)]
mod answer;

use answer::sum_in_pairs;
use tensor::testing::gamma;

#[test]
fn short_sums() {
    assert_eq!(sum_in_pairs(&[]), 0.0);
    assert_eq!(sum_in_pairs(&[3.0]), 3.0);
    assert_eq!(sum_in_pairs(&[1.0, 2.0, 3.0]), 6.0);
}

#[test]
fn a_long_sum() {
    let x = vec![0.1_f32; 100_000];
    let exact = f64::from(0.1_f32) * 100_000.0;
    let error = (f64::from(sum_in_pairs(&x)) - exact).abs();
    // 17 cuts, because 2^17 is the first power of 2 above 100,000
    let bound = gamma(17) * exact;
    assert!(
        error <= bound,
        "{error} is larger than the bound for pairs, {bound}"
    );
}
