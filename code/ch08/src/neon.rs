//! Kernels for Arm64 processors with NEON.
//!
//! The rules are those of the kernels for AVX2: a caller without the
//! feature needs `unsafe` and a proof.
#![allow(unsafe_code)]

use std::arch::aarch64::*;

/// Floats in one register.
pub const LANES: usize = 4;

// ANCHOR: load
/// Load 4 floats into a register.
///
/// # Safety
/// The processor has NEON.
#[inline]
#[target_feature(enable = "neon")]
pub fn load(x: &[f32; 4]) -> float32x4_t {
    // SAFETY: the reference points to 4 floats that we may read.
    unsafe { vld1q_f32(x.as_ptr()) }
}

/// Store the 4 floats of a register.
///
/// # Safety
/// The processor has NEON.
#[inline]
#[target_feature(enable = "neon")]
pub fn store(x: float32x4_t, to: &mut [f32; 4]) {
    // SAFETY: the reference points to 4 floats that only we may write.
    unsafe { vst1q_f32(to.as_mut_ptr(), x) }
}
// ANCHOR_END: load

// ANCHOR: registers
/// What is left when all whole registers are done
type Rest<'a> = (&'a [f32], &'a [f32]);

/// The sums of `x[i] * y[i]` over all whole registers, and the rest
#[inline]
#[target_feature(enable = "neon")]
fn registers<'a, const N: usize>(
    x: &'a [f32],
    y: &'a [f32],
) -> (float32x4_t, Rest<'a>) {
    const { assert!(N > 0) }
    let n = x.len().min(y.len());
    let (x, x_rest) = x[..n].as_chunks::<4>();
    let (y, y_rest) = y[..n].as_chunks::<4>();
    let mut sums = [vdupq_n_f32(0.0); N];
    let (x, x_few) = x.as_chunks::<N>();
    let (y, y_few) = y.as_chunks::<N>();
    for (x, y) in x.iter().zip(y) {
        for i in 0..N {
            sums[i] = vfmaq_f32(sums[i], load(&x[i]), load(&y[i]));
        }
    }
    // ANCHOR_END: registers
    let mut sum = sums[0];
    for s in &sums[1..] {
        sum = vaddq_f32(sum, *s);
    }
    for (x, y) in x_few.iter().zip(y_few) {
        sum = vfmaq_f32(sum, load(x), load(y));
    }
    (sum, (x_rest, y_rest))
}

/// The sum of the lanes
#[inline]
#[target_feature(enable = "neon")]
fn total(sum: float32x4_t) -> f32 {
    vaddvq_f32(sum)
}

/// The sum of all `x[i] * y[i]`, with `N` registers for sums and the
/// rest one by one. If one slice is longer, the rest of it is not used.
///
/// # Safety
/// The processor has NEON.
#[target_feature(enable = "neon")]
pub fn dot<const N: usize>(x: &[f32], y: &[f32]) -> f32 {
    let (sum, (x, y)) = registers::<N>(x, y);
    let mut sum = total(sum);
    for (x, y) in x.iter().zip(y) {
        sum = x.mul_add(*y, sum);
    }
    sum
}

// ANCHOR: filled
/// The same, but the rest goes into a register with zeros behind it.
///
/// # Safety
/// The processor has NEON.
#[target_feature(enable = "neon")]
pub fn dot_filled<const N: usize>(x: &[f32], y: &[f32]) -> f32 {
    let (mut sum, (x, y)) = registers::<N>(x, y);
    if !x.is_empty() {
        let (x, y) = (filled(x), filled(y));
        sum = vfmaq_f32(sum, load(&x), load(&y));
    }
    total(sum)
}

/// Up to 4 floats, with zeros behind them
fn filled(x: &[f32]) -> [f32; 4] {
    let mut all = [0.0; 4];
    all[..x.len()].copy_from_slice(x);
    all
}
// ANCHOR_END: filled
