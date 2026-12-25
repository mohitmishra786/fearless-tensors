#[cfg_attr(feature = "starter", path = "../exercises/ex4_cost.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex4_cost.rs")]
mod answer;

use answer::cost_of_check;

#[test]
fn without_a_chain() {
    assert_eq!(cost_of_check(0.0, 4.0, 2.0, 4.0), 0.5);
    assert_eq!(cost_of_check(0.0, 3.0, 0.0, 6.0), 0.0);
}

#[test]
fn with_a_chain() {
    let sum = cost_of_check(3.0, 4.0, 2.0, 6.0);
    assert_eq!(sum, 0.0, "the chain hides the check");
    // The work alone fits behind the chain, and with the check it does
    // not fit any more.
    assert_eq!(cost_of_check(3.0, 10.0, 6.0, 4.0), 1.0);
}
