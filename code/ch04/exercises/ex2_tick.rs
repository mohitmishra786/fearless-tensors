//! Exercise 2. The clock moves in steps of 40 ns, and the function takes
//! 3 ns. Find out how long it takes, up to 1 percent.
//!
//! Fails with: the clock is too coarse for this

/// Nanoseconds of one call of `f`. `now` reads the clock.
pub fn time_short(
    mut now: impl FnMut() -> f64,
    mut f: impl FnMut(),
) -> f64 {
    let sample = |_| {
        let start = now();
        f();
        now() - start
    };
    let mut samples: Vec<f64> = (0..101).map(sample).collect();
    samples.sort_by(f64::total_cmp);
    samples[50]
}
