//! Exercise 1. A kernel that changes its input needs a fresh copy for
//! each call. The time of the copy does not belong to the kernel.
//!
//! Fails with: the copy was measured too

/// Nanoseconds of one call of `kernel`, as the smallest of 20 samples.
/// `now` reads the clock, and `setup` prepares the input of one call.
pub fn time_after_setup<T>(
    mut now: impl FnMut() -> f64,
    mut setup: impl FnMut() -> T,
    mut kernel: impl FnMut(T),
) -> f64 {
    let sample = |_| {
        let start = now();
        let input = setup();
        kernel(input);
        now() - start
    };
    (0..20).map(sample).fold(f64::INFINITY, f64::min)
}
