#[cfg_attr(feature = "starter", path = "../exercises/ex1_lost.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex1_lost.rs")]
mod answer;

use answer::lost;

#[test]
fn everything_is_lost() {
    let numbers = lost();
    assert!(numbers.len() <= 4);
    assert!(numbers.iter().all(|x| x.is_finite()));
    let sum = numbers.iter().fold(0.0_f32, |sum, x| sum + x);
    assert_eq!(sum, 0.0, "the f32 sum is not 0");
    let exact: f64 = numbers.iter().map(|&x| f64::from(x)).sum();
    assert!(exact >= 1.0, "the exact sum is too small");
}
