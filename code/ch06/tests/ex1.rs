#[cfg_attr(feature = "starter", path = "../exercises/ex1_misses.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_misses.rs"
)]
mod answer;

use answer::misses_per_step;

#[test]
fn all_orders() {
    let n = 1024;
    // The inner loop runs over p, over j, and over i.
    assert_eq!(misses_per_step([n, n, 0], 16), 2.0);
    let ipj = misses_per_step([0, 1, 1], 16);
    assert_eq!(ipj, 0.125, "the first element of a line pays for all");
    assert_eq!(misses_per_step([1, n, 0], 16), 1.0625);
    assert_eq!(misses_per_step([4, 0, 0], 16), 0.25);
}
