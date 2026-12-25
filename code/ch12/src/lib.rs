//! Chapter 12. First versions of functions that the library has now,
//! and versions that are only measured.
#![forbid(unsafe_code)]

use std::f32::consts::LOG2_E;

// ANCHOR: naive
/// e^x / (the sum of all e^x), as in the formula
pub fn softmax_naive(x: &mut [f32]) {
    x.iter_mut().for_each(|x| *x = x.exp());
    let sum: f32 = x.iter().sum();
    x.iter_mut().for_each(|x| *x /= sum);
}
// ANCHOR_END: naive

// ANCHOR: reduce
/// n and r, so that x = n * ln(2) + r and r is small
#[inline(always)]
pub fn reduce(x: f32) -> (i32, f32) {
    const SHIFT: f32 = 12_582_912.0;
    let shifted = x * LOG2_E + SHIFT;
    let n = shifted - SHIFT;
    let r = x - n * (355.0 / 512.0) + n * 2.121_944_4e-4;
    let n = shifted.to_bits().wrapping_sub(SHIFT.to_bits());
    (n.cast_signed(), r)
}
// ANCHOR_END: reduce

// ANCHOR: taylor
/// 1 + r + r^2/2 + ... with `D` terms after the 1
#[inline(always)]
pub fn taylor<const D: usize>(r: f32) -> f32 {
    let mut sum = 1.0;
    for k in (1..=D).rev() {
        sum = sum * (r / k as f32) + 1.0;
    }
    sum
}
// ANCHOR_END: taylor

/// The exponential function of the library with fused multiply-adds
#[inline(always)]
pub fn exp_fused(x: f32) -> f32 {
    const SHIFT: f32 = 12_582_912.0;
    const TERMS: [f32; 7] = [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        1.0 / 2.0,
        1.0,
        1.0,
    ];
    let x = x.clamp(-104.0, 89.0);
    let shifted = x.mul_add(LOG2_E, SHIFT);
    let n = shifted - SHIFT;
    let r = n.mul_add(-355.0 / 512.0, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let mut sum = 1.0 / 5040.0;
    for c in TERMS {
        sum = r.mul_add(sum, c);
    }
    let n = shifted.to_bits().wrapping_sub(SHIFT.to_bits());
    let half = n.cast_signed() >> 1;
    let rest = n.cast_signed() - half;
    let power =
        |n: i32| f32::from_bits((n + 127).cast_unsigned() << 23);
    sum * power(half) * power(rest)
}

// ANCHOR: cut_if
/// Replace negative numbers by 0.
#[inline(always)]
pub fn cut_if(x: &mut [f32]) {
    x.iter_mut().for_each(|x| {
        *x = if *x > 0.0 { *x } else { 0.0 };
    });
}
// ANCHOR_END: cut_if

/// `cut_if` as a function of its own, to look at its instructions
#[inline(never)]
pub fn cut_if_alone(x: &mut [f32]) {
    cut_if(x);
}

// ANCHOR: ulps
/// The distance to the exact result, in steps between two `f32`
pub fn ulps(found: f32, exact: f64) -> f64 {
    let size = (exact as f32).abs().max(f32::MIN_POSITIVE);
    let step = f64::from(size.next_up()) - f64::from(size);
    (f64::from(found) - exact).abs() / step
}
// ANCHOR_END: ulps
