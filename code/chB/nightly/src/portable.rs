//! A dot product with `std::simd`.
#![forbid(unsafe_code)]

// ANCHOR: dot
use std::simd::prelude::*;
use std::simd::{StdFloat, f32x16};

/// The sum of all `x[i] * y[i]`, with four vectors of 16 sums
#[inline(always)]
pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    let (x, x_rest) = x[..n].as_chunks::<16>();
    let (y, y_rest) = y[..n].as_chunks::<16>();
    let mut sums = [f32x16::splat(0.0); 4];

    let (x, x_few) = x.as_chunks::<4>();
    let (y, y_few) = y.as_chunks::<4>();
    for (x, y) in x.iter().zip(y) {
        for i in 0..4 {
            sums[i] = add_product(&x[i], &y[i], sums[i]);
        }
    }
    for (x, y) in x_few.iter().zip(y_few) {
        sums[0] = add_product(x, y, sums[0]);
    }
    let rest = x_rest.iter().zip(y_rest).map(|(x, y)| x * y);
    let sum: f32x16 = sums.into_iter().sum();
    sum.reduce_sum() + rest.sum::<f32>()
}

#[inline(always)]
fn add_product(x: &[f32; 16], y: &[f32; 16], sum: f32x16) -> f32x16 {
    f32x16::from_array(*x).mul_add(f32x16::from_array(*y), sum)
}
// ANCHOR_END: dot
