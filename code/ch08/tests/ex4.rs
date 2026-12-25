#[cfg_attr(feature = "starter", path = "../exercises/ex4_overlap.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_overlap.rs"
)]
mod answer;

use answer::sum;

#[test]
fn every_element_once() {
    for n in 0..40_u32 {
        let x: Vec<f32> = (1..=n).map(|n| n as f32).collect();
        let expected = (n * (n + 1) / 2) as f32;
        assert_eq!(
            sum(&x),
            expected,
            "n = {n}: some elements count twice"
        );
    }
}
