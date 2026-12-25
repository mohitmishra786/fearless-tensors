#[cfg_attr(feature = "starter", path = "../exercises/ex1_max.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex1_max.rs")]
mod answer;

use answer::largest;

#[test]
fn numbers_and_nans() {
    let nan = f32::NAN;
    let mut x: Vec<f32> = (0..20).map(|n| n as f32).collect();
    assert_eq!(largest(&x), 19.0);
    for at in [0, 8, 15, 19] {
        x[at] = nan;
        let expected = x.iter().copied().fold(nan, f32::max);
        assert_eq!(
            largest(&x),
            expected,
            "a NaN must not hide a number"
        );
    }
    x[..8].copy_from_slice(&[7.0; 8]);
    x[8..].fill(nan);
    assert_eq!(largest(&x), 7.0, "a NaN must not hide a number");
    assert!(largest(&[nan; 17]).is_nan());
    assert!(largest(&[]).is_nan());
    assert_eq!(largest(&[f32::NEG_INFINITY; 9]), f32::NEG_INFINITY);
}
