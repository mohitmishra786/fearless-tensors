#[cfg_attr(feature = "starter", path = "../exercises/ex1_break.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_break.rs"
)]
mod answer;

use answer::{ANSWERS, Verdict::*};

#[test]
fn eight_changes() {
    let right =
        [Breaks, Fine, Breaks, Breaks, Breaks, Breaks, Fine, Breaks];
    for (n, (found, right)) in ANSWERS.iter().zip(right).enumerate() {
        assert_eq!(*found, right, "change {}", n + 1);
    }
}
