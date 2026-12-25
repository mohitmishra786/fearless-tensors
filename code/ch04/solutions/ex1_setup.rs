//! Exercise 1. A kernel that changes its input needs a fresh copy for
//! each call. The time of the copy does not belong to the kernel.
//!
//! Read the clock after the setup. With `T` as the argument of the
//! kernel, the input is moved into it, so no call can see an input that
//! was used before. The kernel also drops it, and that is measured. If
//! this matters, let the kernel return its input.
//!
//! A common wrong answer measures the setup alone and subtracts it. The
//! difference of two large, noisy numbers can be negative.

/// Nanoseconds of one call of `kernel`, as the smallest of 20 samples.
/// `now` reads the clock, and `setup` prepares the input of one call.
pub fn time_after_setup<T>(
    mut now: impl FnMut() -> f64,
    mut setup: impl FnMut() -> T,
    mut kernel: impl FnMut(T),
) -> f64 {
    let sample = |_| {
        let input = setup();
        let start = now();
        kernel(input);
        now() - start
    };
    (0..20).map(sample).fold(f64::INFINITY, f64::min)
}
