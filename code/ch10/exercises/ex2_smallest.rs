//! Exercise 2. The size below which threads lose.
//!
//! A product of two n x n matrices has n * n * n steps, and each takes
//! `step` cycles. Threads share the steps, but to start them and to wait
//! for them costs `start` cycles. Return the smallest n for which several
//! threads are faster than one.
//!
//! This version only compares the start with the whole work.
//!
//! Fails with: the threads still lose at n

pub fn smallest(start: f64, step: f64, threads: usize) -> usize {
    let _ = threads;
    (1..).find(|&n: &usize| (n * n * n) as f64 * step > start).unwrap()
}
