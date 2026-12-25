//! Tools for tests: random numbers, an error bound and small shapes.
#![forbid(unsafe_code)]

use crate::{Tensor, TensorError, View};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

// ANCHOR: rng
/// SplitMix64, a small generator. The same seed gives the same numbers
/// on every machine.
pub struct Rng(u64);

impl Rng {
    /// A generator that starts from `seed`.
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    /// The next 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    // ANCHOR_END: rng
    // ANCHOR: unit
    /// A number from 0 to `n - 1`, for `n` up to 2^32.
    pub fn below(&mut self, n: usize) -> usize {
        (((self.next_u64() >> 32) * n as u64) >> 32) as usize
    }

    /// A number from -1 to 1. All of its 24 bits are random.
    pub fn unit(&mut self) -> f32 {
        let bits = (self.next_u64() >> 39) as i32; // 25 bits
        (bits - (1 << 24)) as f32 / (1 << 24) as f32
    }

    // ANCHOR_END: unit
    /// A tensor of such numbers.
    pub fn tensor(
        &mut self,
        shape: &[usize],
    ) -> Result<Tensor<f32>, TensorError> {
        Tensor::from_fn(shape, |_| self.unit())
    }
}

// ANCHOR: gamma
/// The largest relative change that `n` roundings can make together.
pub fn gamma(n: usize) -> f64 {
    let nu = n as f64 * 2.0_f64.powi(-24);
    nu / (1.0 - nu)
}
// ANCHOR_END: gamma

// ANCHOR: sum_bound
/// A sum of products in `f64`, and how far an `f32` result may be away
/// from it, for any order of the additions.
#[derive(Debug, Clone, Copy, Default)]
pub struct Reference {
    /// The sum
    pub sum: f64,
    size: f64,
    terms: usize,
}

impl Reference {
    /// One more product.
    pub fn add(&mut self, x: f32, y: f32) {
        let product = f64::from(x) * f64::from(y); // exact
        self.sum += product;
        self.size += product.abs();
        self.terms += 1;
    }

    // ANCHOR_END: sum_bound
    // ANCHOR: accepts
    /// The largest error that rounding can explain. One rounding more
    /// than the terms need makes up for the errors of the `f64` sum.
    pub fn bound(&self) -> f64 {
        let smallest = f64::from(f32::from_bits(1));
        gamma(self.terms + 1) * self.size + self.terms as f64 * smallest
    }

    /// The error of a result as a fraction of the bound, if it is small
    /// enough. NaN is never small enough.
    pub fn accepts(&self, result: f32) -> Option<f64> {
        let error = (f64::from(result) - self.sum).abs();
        let bound = self.bound();
        let fraction = if error == 0.0 { 0.0 } else { error / bound };
        (fraction <= 1.0).then_some(fraction)
    }
    // ANCHOR_END: accepts
}

// ANCHOR: mismatch
/// The first element that rounding cannot explain.
#[derive(Debug, Clone, Copy)]
pub struct Mismatch {
    /// Row and column
    pub index: [usize; 2],
    /// What the product under test returned
    pub found: f32,
    /// What the definition gives
    pub expected: Reference,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} is {:e}, expected {:e} within {:.1e}",
            self.index,
            self.found,
            self.expected.sum,
            self.expected.bound()
        )
    }
}

// ANCHOR_END: mismatch
// ANCHOR: check_matmul
/// Is `after` = `before` + a * b, up to rounding? Returns the largest
/// error as a fraction of its bound. The shapes have to fit.
pub fn check_matmul(
    a: View<'_, f32>,
    b: View<'_, f32>,
    before: View<'_, f32>,
    after: View<'_, f32>,
) -> Result<f64, Mismatch> {
    let mut largest = 0.0_f64;
    for i in 0..after.shape()[0] {
        for j in 0..after.shape()[1] {
            let mut expected = Reference::default();
            expected.add(before[[i, j]], 1.0);
            for p in 0..b.shape()[0] {
                expected.add(a[[i, p]], b[[p, j]]);
            }
            let found = after[[i, j]];
            let index = [i, j];
            let fraction = expected.accepts(found).ok_or(Mismatch {
                index,
                found,
                expected,
            })?;
            largest = largest.max(fraction);
        }
    }
    Ok(largest)
}
// ANCHOR_END: check_matmul

// ANCHOR: shrink
/// Make a failing case smaller, one size at a time, as long as it still
/// fails.
pub fn shrink<const N: usize>(
    mut case: [usize; N],
    fails: impl Fn([usize; N]) -> bool,
) -> [usize; N] {
    'smaller: loop {
        for d in 0..N {
            let size = case[d];
            for less in [0, size / 2, size.saturating_sub(1)] {
                let mut next = case;
                next[d] = less;
                if less < size && fails(next) {
                    case = next;
                    continue 'smaller;
                }
            }
        }
        return case;
    }
}
// ANCHOR_END: shrink

// ANCHOR: check_shapes
/// Run a test on random shapes with sizes up to `largest`. A failure is
/// made smaller first, and the message has all that is needed to repeat
/// it. A panic counts as a failure.
pub fn check_shapes<const N: usize>(
    seed: u64,
    trials: u64,
    largest: usize,
    test: impl Fn([usize; N], &mut Rng) -> Result<(), String>,
) {
    for seed in seed..seed + trials {
        let run = |shape| {
            let test = || test(shape, &mut Rng::new(seed));
            catch_unwind(AssertUnwindSafe(test))
                .unwrap_or_else(|_| Err("it panicked".to_string()))
        };
        let mut rng = Rng::new(!seed);
        let shape = std::array::from_fn(|_| match rng.below(8) {
            edge @ (0 | 1) => edge,
            _ => rng.below(largest + 1),
        });
        if run(shape).is_err() {
            let small = shrink(shape, |shape| run(shape).is_err());
            let why = run(small).err().unwrap_or_default();
            panic!("seed {seed}, {shape:?} and {small:?} fail: {why}");
        }
    }
}
// ANCHOR_END: check_shapes

// ANCHOR: files
/// A file in the format of `llama2.c`, with as many bytes of weights as
/// you want. They count up: 0.0, 1.0, 2.0 and so on.
pub fn llama_file(header: [i32; 7], weights: usize) -> Vec<u8> {
    let header = header.into_iter().flat_map(i32::to_le_bytes);
    let weights = (0..weights).flat_map(|n| (n as f32).to_le_bytes());
    header.chain(weights).collect()
}

/// A file in the format `safetensors` from its two parts
pub fn safetensors_file(header: &str, data: &[u8]) -> Vec<u8> {
    let length = (header.len() as u64).to_le_bytes();
    [&length, header.as_bytes(), data].concat()
}
// ANCHOR_END: files
