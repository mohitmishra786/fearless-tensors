//! With t threads, the product takes start + work / t cycles. This is
//! less than the work if start < work * (1 - 1 / t).
//!
//! The starter forgets that the threads still have to do their share.
//! With 2 threads this is half of the work, so there must be twice as much
//! of it as the start costs.
//!
//! For 10,000 cycles, 0.1 cycles per step and 4 threads the result is 52.

pub fn smallest(start: f64, step: f64, threads: usize) -> usize {
    let saved = 1.0 - 1.0 / threads as f64;
    (1..)
        .find(|&n: &usize| (n * n * n) as f64 * step * saved > start)
        .unwrap()
}
