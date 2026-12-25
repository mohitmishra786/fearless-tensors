#[cfg_attr(feature = "starter", path = "../exercises/ex4_large.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_large.rs"
)]
mod answer;

use answer::root_mean_square;

#[test]
fn numbers_of_every_size() {
    for size in [1.0, 1e-3, 1e10, 1e20, 5e37, 1e-20, 1e-40] {
        let x = [3.0 * size, -4.0 * size, 5.0 * size, 0.0];
        let exact = x.iter().map(|x| f64::from(*x).powi(2));
        let exact = (exact.sum::<f64>() / 4.0).sqrt();
        let found = root_mean_square(&x);
        let error = (f64::from(found) - exact).abs() / exact;
        assert!(error < 1e-4, "{size:e}: found {found}");
    }
}

#[test]
fn nothing_but_zeros() {
    assert_eq!(root_mean_square(&[0.0; 5]), 0.0);
    assert_eq!(root_mean_square(&[]), 0.0);
}
