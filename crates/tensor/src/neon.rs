//! The kernel for Arm64, with four elements of `a` in each register.
#![allow(unsafe_code)]

use std::arch::aarch64::*;

// ANCHOR: load
#[inline]
#[target_feature(enable = "neon")]
fn load(x: &[f32; 4]) -> float32x4_t {
    // SAFETY: the array has the four elements that are read.
    unsafe { vld1q_f32(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store(x: float32x4_t, to: &mut [f32; 4]) {
    // SAFETY: the array has room for the four elements.
    unsafe { vst1q_f32(to.as_mut_ptr(), x) }
}
// ANCHOR_END: load

// ANCHOR: tile
/// The product of a panel of `a` with 8 rows and a panel of `b` with 12
/// columns
///
/// # Safety
///
/// The processor must have NEON.
#[inline]
#[target_feature(enable = "neon")]
pub fn tile(a: &[f32], b: &[f32]) -> [[f32; 12]; 8] {
    let mut sums = [[vdupq_n_f32(0.0); 3]; 8];
    let (a, _) = a.as_chunks::<4>().0.as_chunks::<2>();
    let (b, _) = b.as_chunks::<4>().0.as_chunks::<3>();
    for (a, b) in a.iter().zip(b) {
        let b = [load(&b[0]), load(&b[1]), load(&b[2])];
        let (upper, lower) = sums.split_at_mut(4);
        add_rows(upper, load(&a[0]), b);
        add_rows(lower, load(&a[1]), b);
    }
    let mut tile = [[0.0; 12]; 8];
    for (row, sums) in tile.iter_mut().zip(sums) {
        for (to, sum) in row.as_chunks_mut().0.iter_mut().zip(sums) {
            store(sum, to);
        }
    }
    tile
}
// ANCHOR_END: tile

// ANCHOR: add_rows
/// Four rows of the tile. Each takes another lane of `a`.
#[inline]
#[target_feature(enable = "neon")]
fn add_rows(
    sums: &mut [[float32x4_t; 3]],
    a: float32x4_t,
    b: [float32x4_t; 3],
) {
    for v in 0..3 {
        sums[0][v] = vfmaq_laneq_f32::<0>(sums[0][v], b[v], a);
        sums[1][v] = vfmaq_laneq_f32::<1>(sums[1][v], b[v], a);
        sums[2][v] = vfmaq_laneq_f32::<2>(sums[2][v], b[v], a);
        sums[3][v] = vfmaq_laneq_f32::<3>(sums[3][v], b[v], a);
    }
}
// ANCHOR_END: add_rows
