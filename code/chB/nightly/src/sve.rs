//! SVE: vectors with a length that only the processor knows.

use std::arch::aarch64::*;
use std::arch::is_aarch64_feature_detected;

/// Proof that this processor has SVE
#[derive(Clone, Copy, Debug)]
pub struct Sve(());

impl Sve {
    /// Ask the processor.
    pub fn detect() -> Option<Sve> {
        is_aarch64_feature_detected!("sve").then_some(Sve(()))
    }

    /// Floats in one register
    pub fn lanes(self) -> usize {
        // SAFETY: only `detect` makes this type, and it has asked.
        unsafe { lanes() }
    }

    /// The sum of all `x[i] * y[i]`
    pub fn dot(self, x: &[f32], y: &[f32]) -> f32 {
        // SAFETY: as in `lanes`.
        unsafe { dot(x, y) }
    }
}

#[target_feature(enable = "sve")]
fn lanes() -> usize {
    svcntw() as usize
}

// ANCHOR: dot
#[target_feature(enable = "sve")]
fn dot(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    let mut sum = svdup_n_f32(0.0);
    let mut i = 0;
    while i < n {
        // true for each lane l with i + l < n
        let some = svwhilelt_b32_u64(i as u64, n as u64);
        // SAFETY: only these lanes are read, and i < n.
        let a = unsafe { svld1_f32(some, x.as_ptr().add(i)) };
        // SAFETY: as above.
        let b = unsafe { svld1_f32(some, y.as_ptr().add(i)) };
        sum = svmla_f32_m(some, sum, a, b);
        i += svcntw() as usize;
    }
    svaddv_f32(svptrue_b32(), sum)
}
// ANCHOR_END: dot
