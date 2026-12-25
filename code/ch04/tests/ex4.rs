#[cfg_attr(feature = "starter", path = "../exercises/ex4_peak.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex4_peak.rs")]
mod answer;

use answer::flops_per_cycle;

#[test]
fn enough_chains() {
    assert_eq!(flops_per_cycle(2, 4, 8, 8), 32.0);
    assert_eq!(flops_per_cycle(2, 4, 8, 12), 32.0);
    assert_eq!(flops_per_cycle(4, 4, 4, 16), 32.0);
}

#[test]
fn few_chains() {
    let one = flops_per_cycle(2, 4, 8, 1);
    assert_eq!(one, 4.0, "{one} is too many for so few chains");
    assert_eq!(flops_per_cycle(2, 4, 8, 3), 12.0);
}
