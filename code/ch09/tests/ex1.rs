#[cfg_attr(feature = "starter", path = "../exercises/ex1_shape.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_shape.rs"
)]
mod answer;

use answer::{cycles, fits};

#[test]
fn registers() {
    assert!(fits(6, 2, 16), "6 x 2 needs 15 registers");
    assert!(fits(4, 3, 16), "4 x 3 needs 16 registers");
    assert!(!fits(7, 2, 16), "7 x 2 needs 17 registers");
    assert!(!fits(5, 3, 16), "5 x 3 needs 19 registers");
    assert!(fits(8, 3, 32), "8 x 3 needs 28 registers");
}

#[test]
fn rounds() {
    assert_eq!(cycles(4, 1, 4), 4.0, "the latency");
    assert_eq!(cycles(6, 2, 4), 6.0, "the units");
    assert_eq!(cycles(12, 1, 4), 6.5, "the loads of 12 x 1");
}
