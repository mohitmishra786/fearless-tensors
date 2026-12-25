//! Sums and dot products, from one element at a time to eight.
#![deny(unsafe_code)]

#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "aarch64")]
pub mod neon;
pub mod wide;

// ANCHOR: sum_loop
#[inline(never)]
pub fn sum_loop(x: &[f32]) -> f32 {
    let mut sum = 0.0;
    for x in x {
        sum += x;
    }
    sum
}
// ANCHOR_END: sum_loop

// ANCHOR: sum_whole
#[inline(never)]
pub fn sum_whole(x: &[u32]) -> u32 {
    let mut sum = 0_u32;
    for x in x {
        sum = sum.wrapping_add(*x);
    }
    sum
}
// ANCHOR_END: sum_whole

// ANCHOR: sum_lanes
#[inline(never)]
pub fn sum_lanes(x: &[f32]) -> f32 {
    let (x, rest) = x.as_chunks::<8>();
    let mut sums = [0.0; 8];
    for x in x {
        for i in 0..8 {
            sums[i] += x[i];
        }
    }
    sums.iter().chain(rest).sum()
}
// ANCHOR_END: sum_lanes

// ANCHOR: sum_algebraic
#[inline(never)]
pub fn sum_algebraic(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |sum, x| sum.algebraic_add(*x))
}
// ANCHOR_END: sum_algebraic

// ANCHOR: dot
#[inline(never)]
pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}
// ANCHOR_END: dot

// ANCHOR: dot_mul_add
#[inline(never)]
pub fn dot_mul_add(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).fold(0.0, |sum, (x, y)| x.mul_add(*y, sum))
}
// ANCHOR_END: dot_mul_add

// ANCHOR: dot_algebraic
#[inline(always)]
fn algebraic(x: &[f32], y: &[f32]) -> f32 {
    x.iter()
        .zip(y)
        .fold(0.0, |sum, (x, y)| sum.algebraic_add(x.algebraic_mul(*y)))
}

#[inline(never)]
pub fn dot_algebraic(x: &[f32], y: &[f32]) -> f32 {
    algebraic(x, y)
}
// ANCHOR_END: dot_algebraic

// ANCHOR: kahan
/// A sum that remembers what each addition lost, and gives it back.
pub fn kahan(x: &[f32]) -> f32 {
    let (mut sum, mut lost) = (0.0_f32, 0.0_f32);
    for x in x {
        let x = x - lost;
        let new = sum + x;
        lost = (new - sum) - x;
        sum = new;
    }
    sum
}
// ANCHOR_END: kahan

// ANCHOR: kahan_algebraic
/// The same with operations that the compiler may rearrange.
pub fn kahan_algebraic(x: &[f32]) -> f32 {
    let (mut sum, mut lost) = (0.0_f32, 0.0_f32);
    for x in x {
        let x = x.algebraic_sub(lost);
        let new = sum.algebraic_add(x);
        lost = new.algebraic_sub(sum).algebraic_sub(x);
        sum = new;
    }
    sum
}
// ANCHOR_END: kahan_algebraic
