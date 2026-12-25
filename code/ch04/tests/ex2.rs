#[cfg_attr(feature = "starter", path = "../exercises/ex2_tick.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex2_tick.rs")]
mod answer;

use answer::time_short;
use std::cell::Cell;

#[test]
fn shorter_than_a_step() {
    let time = Cell::new(0.0_f64);
    let now = || (time.get() / 40.0).floor() * 40.0;
    let ns = time_short(now, || time.set(time.get() + 3.0));
    assert!(
        (ns - 3.0).abs() <= 0.03,
        "{ns} ns, the clock is too coarse for this"
    );
}
