#[cfg_attr(
    feature = "starter",
    path = "../exercises/ex1_differences.rs"
)]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_differences.rs"
)]
mod answer;

mod common;

use answer::differences;

#[test]
fn right_numbers() {
    let mut y = [9.0; 5];
    differences(&[1.0, 4.0, 2.0, 2.0], &mut y);
    assert_eq!(y, [3.0, -2.0, 0.0, 9.0, 9.0]);
    let mut short = [9.0; 1];
    differences(&[1.0, 4.0, 2.0], &mut short);
    assert_eq!(short, [3.0]);
    differences(&[], &mut y);
    differences(&[1.0], &mut []);
}

#[test]
fn no_panic() {
    let asm = common::assembly("ex1_differences");
    assert!(!asm.contains("panic"), "there is a path to a panic");
}
