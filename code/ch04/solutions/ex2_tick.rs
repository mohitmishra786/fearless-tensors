//! Exercise 2. The clock moves in steps of 40 ns, and the function takes
//! 3 ns. Find out how long it takes, up to 1 percent.
//!
//! Each reading of the clock is wrong by less than one step, so the
//! difference of two readings is wrong by less than 40 ns as well. For 1
//! percent, the time between them has to be at least 100 steps. Double
//! the number of calls until it is, then divide.
//!
//! The mean of many single calls would also come near 3 ns here. On a
//! real machine each reading of the clock takes longer than the call,
//! and the mean would contain that.

/// Nanoseconds of one call of `f`. `now` reads the clock.
pub fn time_short(
    mut now: impl FnMut() -> f64,
    mut f: impl FnMut(),
) -> f64 {
    let mut calls = 1;
    loop {
        let start = now();
        for _ in 0..calls {
            f();
        }
        let passed = now() - start;
        if passed >= 100.0 * 40.0 {
            return passed / f64::from(calls);
        }
        calls *= 2;
    }
}
