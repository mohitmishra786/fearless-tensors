//! A timer for small functions.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fmt;
use std::hint::black_box;
use std::time::Instant;

// ANCHOR: summary
/// What one call takes, in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// Half of the samples were faster and half were slower
    pub median: f64,
    /// A quarter of the samples were faster than this
    pub low: f64,
    /// A quarter of the samples were slower than this
    pub high: f64,
}

impl Summary {
    /// The names of the columns that `Display` writes.
    pub const COLUMNS: &str = "median_ns,low_ns,high_ns";

    /// Sort the samples, and take the ones at the three places.
    pub fn of(mut samples: Vec<f64>) -> Summary {
        assert!(!samples.is_empty(), "no samples");
        samples.sort_by(f64::total_cmp);
        let last = samples.len() - 1;
        let [low, median, high] =
            [1, 2, 3].map(|n| samples[n * last / 4]);
        Summary { median, low, high }
    }
}
// ANCHOR_END: summary

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.3},{:.3},{:.3}", self.median, self.low, self.high)
    }
}

/// Samples of one measurement
pub const SAMPLES: usize = 51;
/// A sample takes at least this long, in nanoseconds
pub const SAMPLE_NS: f64 = 200_000.0;

// ANCHOR: time
/// Measure `f`. Its result goes through `black_box`.
pub fn time<R>(f: impl FnMut() -> R) -> Summary {
    let start = Instant::now();
    time_with(|| start.elapsed().as_nanos() as f64, f)
}

/// The same with another clock, which returns nanoseconds.
pub fn time_with<R>(
    mut now: impl FnMut() -> f64,
    mut f: impl FnMut() -> R,
) -> Summary {
    let mut sample = |calls: u64| {
        let start = now();
        for _ in 0..calls {
            black_box(f());
        }
        now() - start
    };
    // Find out how many calls fill a sample. This is the warm-up, too.
    let mut calls = 1;
    while sample(calls) < SAMPLE_NS && calls < 1 << 32 {
        calls *= 2;
    }
    let one = |_| sample(calls) / calls as f64;
    Summary::of((0..SAMPLES).map(one).collect())
}
// ANCHOR_END: time

// ANCHOR: few
/// A few samples of one call each, for functions that take long.
pub fn time_few<R>(
    samples: usize,
    mut f: impl FnMut() -> R,
) -> Summary {
    let mut one = || {
        let start = Instant::now();
        black_box(f());
        start.elapsed().as_nanos() as f64
    };
    one(); // the warm-up
    Summary::of((0..samples).map(|_| one()).collect())
}
// ANCHOR_END: few

// ANCHOR: clock_ghz
/// Cycles per nanosecond, from a chain of additions and exclusive ors.
/// Each one needs the result before it and takes one cycle.
pub fn clock_ghz() -> f64 {
    const STEPS: u64 = 10_000;
    2.0 * STEPS as f64 / time(|| chain(STEPS)).median
}

/// A chain of `2 * steps` operations of one cycle each.
pub fn chain(steps: u64) -> u64 {
    let (mut x, key) = black_box((1_u64, 0x9e37_79b9_7f4a_7c15));
    for i in 0..steps {
        x = (x ^ i).wrapping_add(key);
    }
    x
}
// ANCHOR_END: clock_ghz
