//! The timer, tested with a clock that the test moves.

use bench::{SAMPLE_NS, SAMPLES, Summary, time_with};
use std::cell::Cell;

#[test]
fn the_three_places() {
    let samples = (0..=100).rev().map(f64::from).collect();
    let expected = Summary { median: 50.0, low: 25.0, high: 75.0 };
    assert_eq!(Summary::of(samples), expected);
    let one = Summary { median: 7.0, low: 7.0, high: 7.0 };
    assert_eq!(Summary::of(vec![7.0]), one);
}

// ANCHOR: fake_clock
#[test]
fn a_call_shorter_than_a_tick() {
    let now = Cell::new(0.0);
    let clock = || (now.get() / 40.0_f64).floor() * 40.0;
    let result = time_with(clock, || now.set(now.get() + 3.0));
    assert!((result.median - 3.0).abs() < 0.01, "{result:?}");
}
// ANCHOR_END: fake_clock

#[test]
fn one_slow_call_does_not_matter() {
    let (now, calls) = (Cell::new(0.0), Cell::new(0));
    let result = time_with(
        || now.get(),
        || {
            calls.set(calls.get() + 1);
            let slow = calls.get() == 20;
            now.set(now.get() + if slow { 1e6 } else { SAMPLE_NS });
        },
    );
    assert_eq!(result.median, SAMPLE_NS);
    assert_eq!(result.high, SAMPLE_NS);
    assert_eq!(calls.get(), SAMPLES + 1);
}

#[test]
fn a_clock_that_stands_still() {
    // The calls end at a limit. Without work, the loop is cheap.
    if !cfg!(debug_assertions) {
        assert_eq!(time_with(|| 0.0, || ()).median, 0.0);
    }
}
