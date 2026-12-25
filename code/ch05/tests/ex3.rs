#[cfg_attr(feature = "starter", path = "../exercises/ex3_table.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_table.rs"
)]
mod answer;

mod common;

use answer::total;

#[test]
fn right_sum() {
    let values: Vec<u32> = (0..300).collect();
    assert_eq!(total(&[1, 2, 255], &values), 258);
    assert_eq!(total(&[], &values), 0);
}

#[test]
#[should_panic]
fn too_few_values() {
    total(&[200], &[1; 200]);
}

#[test]
fn one_check() {
    let asm = common::assembly("ex3_table");
    assert!(
        !asm.contains("panic_bounds_check"),
        "the loop still checks"
    );
}
