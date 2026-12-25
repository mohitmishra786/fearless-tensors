#[cfg_attr(feature = "starter", path = "../exercises/ex3_fair.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex3_fair.rs")]
mod answer;

use answer::ratio;
use std::cell::Cell;

/// Each call makes the machine a little slower.
fn compare(a: f64, b: f64) -> f64 {
    let (time, slow) = (Cell::new(0.0), Cell::new(1.0));
    let call = |ns: f64| {
        time.set(time.get() + ns * slow.get());
        slow.set(slow.get() * 1.003);
    };
    ratio(|| time.get(), || call(a), || call(b))
}

#[test]
fn a_machine_that_slows_down() {
    for (a, b) in [(100.0, 100.0), (100.0, 200.0), (300.0, 100.0)] {
        let (found, expected) = (compare(a, b), b / a);
        assert!(
            (found / expected - 1.0).abs() < 0.01,
            "{found} in place of {expected}, the machine was compared \
             and not the functions"
        );
    }
}
