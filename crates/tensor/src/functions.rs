//! The functions of a neural network between its products. They use no
//! fused multiply-add, so each processor calculates the same bits.
#![forbid(unsafe_code)]

use crate::{Cpu, TensorError};
use std::f32::consts::LOG2_E;

// ANCHOR: constants
/// ln(2) in two parts. The first one is 355 / 512.
const LN2_HIGH: f32 = 355.0 / 512.0;
const LN2_LOW: f32 = -2.121_944_4e-4;

/// 1.5 * 2^23. A number that is added to it loses its fraction.
const SHIFT: f32 = 12_582_912.0;

/// 1 / n!, from n = 7 down to 0
const TAYLOR: [f32; 8] = [
    1.0 / 5040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    1.0 / 2.0,
    1.0,
    1.0,
];
// ANCHOR_END: constants

// ANCHOR: exp
/// e to the power of x. Chapter 12 states the error, and a program
/// there checks it for every `f32`.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-104.0, 89.0); // beyond them it is 0 or infinity
    let shifted = x * LOG2_E + SHIFT;
    let n = shifted - SHIFT;
    let r = x - n * LN2_HIGH - n * LN2_LOW;

    let mut sum = TAYLOR[0];
    for c in &TAYLOR[1..] {
        sum = sum * r + c;
    }

    // 2^n in two factors, since 2^128 is not an f32
    let bits = shifted.to_bits().wrapping_sub(SHIFT.to_bits());
    let n = bits.cast_signed();
    let half = n >> 1;
    sum * power_of_2(half) * power_of_2(n - half)
}

/// 2^n for n from -126 to 127, from the bits of the exponent
#[inline(always)]
fn power_of_2(n: i32) -> f32 {
    f32::from_bits((n + 127).cast_unsigned() << 23)
}
// ANCHOR_END: exp

// ANCHOR: silu
/// x / (1 + e^-x), which is close to 0 below zero and to x above it
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}
// ANCHOR_END: silu

// ANCHOR: fold
/// Combine all elements in `L` lanes, and then the lanes.
#[inline(always)]
fn fold<const L: usize>(
    x: &[f32],
    start: f32,
    f: impl Fn(f32, f32) -> f32,
) -> f32 {
    let (chunks, rest) = x.as_chunks::<L>();
    let mut lanes = [start; L];
    for chunk in chunks {
        for l in 0..L {
            lanes[l] = f(lanes[l], chunk[l]);
        }
    }
    lanes.iter().chain(rest).fold(start, |sum, &x| f(sum, x))
}

#[inline(always)]
fn sum(x: &[f32]) -> f32 {
    fold::<32>(x, 0.0, |sum, x| sum + x)
}

/// The largest element that is a number, or -infinity
#[inline(always)]
fn largest(x: &[f32]) -> f32 {
    let start = f32::NEG_INFINITY;
    fold::<32>(x, start, |max, x| if x > max { x } else { max })
}
// ANCHOR_END: fold

/// Added to a mean before we divide by it, so that it is never 0
const EPSILON: f32 = 1e-5;

impl Cpu {
    /// Replace each element by e to its power.
    pub fn exp(self, x: &mut [f32]) {
        self.run(|| x.iter_mut().for_each(|x| *x = exp(*x)));
    }

    // ANCHOR: softmax
    /// Replace the elements by e^x / (the sum of all e^x). They are
    /// positive then, and their sum is 1. A NaN makes all of them NaN,
    /// and so does a largest element that is infinite.
    pub fn softmax(self, x: &mut [f32]) {
        self.run(|| {
            let max = largest(x);
            x.iter_mut().for_each(|x| *x = exp(*x - max));
            let scale = 1.0 / sum(x);
            x.iter_mut().for_each(|x| *x *= scale);
        });
    }
    // ANCHOR_END: softmax

    // ANCHOR: rms_norm
    /// Divide the elements by the root of their mean square, and
    /// multiply each one by its weight.
    ///
    /// The square of a number above 2e19 is infinite, and then all
    /// elements become 0.
    pub fn rms_norm(
        self,
        x: &mut [f32],
        weights: &[f32],
    ) -> Result<(), TensorError> {
        let (expected, found) = (x.len(), weights.len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        let mean = self.dot(x, x)? / x.len().max(1) as f32;
        let scale = 1.0 / (mean + EPSILON).sqrt();
        self.run(|| {
            let pairs = x.iter_mut().zip(weights);
            pairs.for_each(|(x, w)| *x *= scale * w);
        });
        Ok(())
    }
    // ANCHOR_END: rms_norm

    // ANCHOR: layer_norm
    /// Subtract the mean, divide by the standard deviation, then
    /// multiply each element by its weight and add its bias.
    pub fn layer_norm(
        self,
        x: &mut [f32],
        weights: &[f32],
        biases: &[f32],
    ) -> Result<(), TensorError> {
        for found in [weights.len(), biases.len()] {
            if x.len() != found {
                let expected = x.len();
                return Err(TensorError::Count { expected, found });
            }
        }
        let n = x.len().max(1) as f32;
        let mean = self.run(|| sum(x)) / n;
        self.run(|| x.iter_mut().for_each(|x| *x -= mean));
        let variance = self.dot(x, x)? / n;
        let scale = 1.0 / (variance + EPSILON).sqrt();
        self.run(|| {
            let with = weights.iter().zip(biases);
            let all = x.iter_mut().zip(with);
            all.for_each(|(x, (w, b))| *x = *x * scale * w + b);
        });
        Ok(())
    }
    // ANCHOR_END: layer_norm
}
