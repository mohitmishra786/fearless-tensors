//! The functions that chapter 4 measures.
#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::{Duration, Instant};

// ANCHOR: sum_of_squares
pub fn sum_of_squares(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |sum, x| sum + x * x)
}
// ANCHOR_END: sum_of_squares

// ANCHOR: ignored
/// How long do 1000 calls take?
#[inline(never)]
pub fn ignored(x: &[f32]) -> Duration {
    let start = Instant::now();
    for _ in 0..1000 {
        sum_of_squares(x);
    }
    start.elapsed()
}
// ANCHOR_END: ignored

// ANCHOR: count_up
/// 0 + 1 + 2 + ... + (n - 1)
#[inline(never)]
pub fn count_up(n: u64) -> u64 {
    (0..n).fold(0, u64::wrapping_add)
}
// ANCHOR_END: count_up

// ANCHOR: boxed
/// `black_box` in the wrong place.
pub fn boxed_elements(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |sum, x| sum + black_box(x * x))
}
// ANCHOR_END: boxed

/// y += a * x
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

// ANCHOR: chains
/// Several sums at once. Each step adds a * b to all of them.
#[inline(always)]
fn chains<const LANES: usize, const CHAINS: usize>(
    steps: usize,
    a: f32,
    b: f32,
    mut sums: [[f32; LANES]; CHAINS],
) -> [[f32; LANES]; CHAINS] {
    for _ in 0..steps {
        for sum in &mut sums {
            for lane in sum {
                *lane = a.mul_add(b, *lane);
            }
        }
    }
    sums
}
// ANCHOR_END: chains

/// Floats in one register of the builds that `measure.sh` makes.
pub const LANES: usize =
    if cfg!(target_arch = "x86_64") { 8 } else { 4 };

/// One sum in a register.
#[inline(never)]
pub fn one_sum(
    steps: usize,
    a: f32,
    b: f32,
    sums: [[f32; LANES]; 1],
) -> [[f32; LANES]; 1] {
    chains(steps, a, b, sums)
}

// ANCHOR: many_sums
/// Enough sums to keep every processor of this book busy.
#[inline(never)]
pub fn many_sums(
    steps: usize,
    a: f32,
    b: f32,
    sums: [[f32; 8]; 12],
) -> [[f32; 8]; 12] {
    chains(steps, a, b, sums)
}
// ANCHOR_END: many_sums

// ANCHOR: from_arrays
/// The same work, with `a` and `b` as arrays.
#[inline(never)]
pub fn from_arrays(
    steps: usize,
    a: &[f32; 4],
    b: &[f32; 4],
    mut sums: [[f32; 4]; 24],
) -> [[f32; 4]; 24] {
    for _ in 0..steps {
        for sum in &mut sums {
            for n in 0..4 {
                sum[n] = a[n].mul_add(b[n], sum[n]);
            }
        }
    }
    sums
}
// ANCHOR_END: from_arrays
