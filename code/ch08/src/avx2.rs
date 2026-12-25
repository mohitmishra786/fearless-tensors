//! Kernels for x86-64 processors with AVX2 and FMA.
//!
//! All functions here need both features. Rust lets a function call
//! them if it has the same features. Every other caller needs `unsafe`,
//! and a proof that the processor has them, such as a `Cpu` of the library.
#![allow(unsafe_code)]

use std::arch::x86_64::*;

/// Floats in one register.
pub const LANES: usize = 8;

// ANCHOR: load
/// Load 8 floats into a register.
///
/// # Safety
/// The processor has AVX2 and FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn load(x: &[f32; 8]) -> __m256 {
    // SAFETY: the reference points to 8 floats that we may read. This
    // instruction does not need an aligned address.
    unsafe { _mm256_loadu_ps(x.as_ptr()) }
}

/// Store the 8 floats of a register.
///
/// # Safety
/// The processor has AVX2 and FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn store(x: __m256, to: &mut [f32; 8]) {
    // SAFETY: the reference points to 8 floats that only we may write.
    unsafe { _mm256_storeu_ps(to.as_mut_ptr(), x) }
}
// ANCHOR_END: load

// ANCHOR: registers
/// What is left when all whole registers are done
type Rest<'a> = (&'a [f32], &'a [f32]);

/// The sums of `x[i] * y[i]` over all whole registers, and the rest
#[inline]
#[target_feature(enable = "avx2,fma")]
fn registers<'a, const N: usize>(
    x: &'a [f32],
    y: &'a [f32],
) -> (__m256, Rest<'a>) {
    const { assert!(N > 0) }
    let n = x.len().min(y.len());
    let (x, x_rest) = x[..n].as_chunks::<8>();
    let (y, y_rest) = y[..n].as_chunks::<8>();
    let mut sums = [_mm256_setzero_ps(); N];
    let (x, x_few) = x.as_chunks::<N>();
    let (y, y_few) = y.as_chunks::<N>();
    for (x, y) in x.iter().zip(y) {
        for i in 0..N {
            sums[i] =
                _mm256_fmadd_ps(load(&x[i]), load(&y[i]), sums[i]);
        }
    }
    // ANCHOR_END: registers
    let mut sum = sums[0];
    for s in &sums[1..] {
        sum = _mm256_add_ps(sum, *s);
    }
    for (x, y) in x_few.iter().zip(y_few) {
        sum = _mm256_fmadd_ps(load(x), load(y), sum);
    }
    (sum, (x_rest, y_rest))
}

/// The sum of the lanes
#[inline]
#[target_feature(enable = "avx2,fma")]
fn total(sum: __m256) -> f32 {
    let mut lanes = [0.0; 8];
    store(sum, &mut lanes);
    lanes.iter().sum()
}

/// The sum of all `x[i] * y[i]`, with `N` registers for sums and the
/// rest one by one. If one slice is longer, the rest of it is not used.
///
/// # Safety
/// The processor has AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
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
/// The processor has AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
pub fn dot_filled<const N: usize>(x: &[f32], y: &[f32]) -> f32 {
    let (mut sum, (x, y)) = registers::<N>(x, y);
    if !x.is_empty() {
        let (x, y) = (filled(x), filled(y));
        sum = _mm256_fmadd_ps(load(&x), load(&y), sum);
    }
    total(sum)
}

/// Up to 8 floats, with zeros behind them
fn filled(x: &[f32]) -> [f32; 8] {
    let mut all = [0.0; 8];
    all[..x.len()].copy_from_slice(x);
    all
}
// ANCHOR_END: filled
