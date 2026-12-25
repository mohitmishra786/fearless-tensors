#[cfg_attr(feature = "starter", path = "../exercises/ex3_model.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_model.rs"
)]
mod answer;

use answer::{cycles, enough};

#[test]
fn two_limits() {
    assert_eq!(cycles(4, 2, 8, 1), 0.5);
    assert_eq!(cycles(4, 2, 8, 4), 0.125);
    let best = cycles(4, 2, 8, 8);
    assert_eq!(best, 1.0 / 16.0);
    assert_eq!(
        cycles(4, 2, 8, 12),
        best,
        "more sums do not help for ever"
    );
}

#[test]
fn where_they_meet() {
    for (latency, per_cycle) in [(4, 2), (3, 2), (4, 4), (5, 1)] {
        let n = enough(latency, per_cycle);
        let at = |sums| cycles(latency, per_cycle, 4, sums);
        assert_eq!(at(n), at(n + 1));
        assert!(n == 1 || at(n - 1) > at(n));
    }
}
