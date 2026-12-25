//! Chapter 13. The instruction that saturates, a model of it, and a
//! version that is only measured.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// ANCHOR: model
/// One of the 16 results of `_mm256_maddubs_epi16`: two products and
/// their sum, which becomes the closest `i16` if it is none.
pub fn pair(x: [u8; 2], y: [i8; 2]) -> i16 {
    let product = |i: usize| i32::from(x[i]) * i32::from(y[i]);
    let sum = product(0) + product(1);
    sum.clamp(i16::MIN.into(), i16::MAX.into()) as i16
}
// ANCHOR_END: model

// ANCHOR: maddubs
/// The sum of all products, as many programs calculate it on x86-64
pub fn dot_by_pairs(x: &[u8; 32], y: &[i8; 32]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has just said that it has AVX2.
        let sums = unsafe { maddubs(x, y) };
        return sums.into_iter().map(i32::from).sum();
    }
    let pairs = x.as_chunks().0.iter().zip(y.as_chunks().0);
    pairs.map(|(&x, &y)| i32::from(pair(x, y))).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn maddubs(x: &[u8; 32], y: &[i8; 32]) -> [i16; 16] {
    let mut sums = [0; 16];
    // SAFETY: all three arrays have 32 bytes.
    unsafe {
        let x = _mm256_loadu_si256(x.as_ptr().cast());
        let y = _mm256_loadu_si256(y.as_ptr().cast());
        let pairs = _mm256_maddubs_epi16(x, y);
        _mm256_storeu_si256(sums.as_mut_ptr().cast(), pairs);
    }
    sums
}
// ANCHOR_END: maddubs

/// `dot_halves` for IEEE halves with the instruction for them, if the
/// processor has it
pub fn dot_f16c(x: &[u16], y: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        // SAFETY: the processor has just said that it has all three.
        return Some(unsafe { f16c(x, y) });
    }
    let _ = (x, y);
    None
}

// ANCHOR: f16c
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
fn f16c(x: &[u16], y: &[f32]) -> f32 {
    let (x, x_rest) = x.as_chunks::<8>();
    let (y, y_rest) = y.as_chunks::<8>();
    let mut sums = [_mm256_setzero_ps(); 4];
    for (x, y) in x.chunks(4).zip(y.chunks(4)) {
        for (sum, (x, y)) in sums.iter_mut().zip(x.iter().zip(y)) {
            // SAFETY: the arrays have 16 and 32 bytes.
            let (x, y) = unsafe {
                let x = _mm_loadu_si128(x.as_ptr().cast());
                (x, _mm256_loadu_ps(y.as_ptr()))
            };
            *sum = _mm256_fmadd_ps(_mm256_cvtph_ps(x), y, *sum);
        }
    }
    let mut lanes = [0.0_f32; 8];
    let sum = _mm256_add_ps(
        _mm256_add_ps(sums[0], sums[1]),
        _mm256_add_ps(sums[2], sums[3]),
    );
    // SAFETY: the array has room for 32 bytes.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum) };
    let rest = x_rest.iter().zip(y_rest);
    let rest = rest.map(|(&x, y)| tensor::half::from_f16(x) * y);
    lanes.into_iter().chain(rest).sum()
}
// ANCHOR_END: f16c

/// A number that is rarely far from 0, like most weights of a model:
/// the sum of eight random numbers
pub fn bell(rng: &mut tensor::testing::Rng) -> f32 {
    (0..8).map(|_| rng.unit()).sum()
}
