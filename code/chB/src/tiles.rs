//! The tile with 32 columns, written in three ways.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// `R` rows with two registers of 16 floats
pub type Tile<const R: usize> = [[[f32; 16]; 2]; R];

// ANCHOR: registers
/// The product of two panels, with an array for each register
#[inline(always)]
pub fn registers<const R: usize>(a: &[f32], b: &[f32]) -> Tile<R> {
    let mut tile = [[[0.0_f32; 16]; 2]; R];
    let (a, _) = a.as_chunks::<R>();
    let (b, _) = b.as_chunks::<16>();
    let (b, _) = b.as_chunks::<2>();
    for (a, b) in a.iter().zip(b) {
        for (a, row) in a.iter().zip(&mut tile) {
            for (b, sum) in b.iter().zip(row) {
                *sum = std::array::from_fn(|l| a.mul_add(b[l], sum[l]));
            }
        }
    }
    tile
}
// ANCHOR_END: registers

// ANCHOR: intrinsics
/// The same with the types of the processor
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub fn intrinsics<const R: usize>(a: &[f32], b: &[f32]) -> Tile<R> {
    let mut tile = [[_mm512_setzero_ps(); 2]; R];
    let (a, _) = a.as_chunks::<R>();
    let (b, _) = b.as_chunks::<16>();
    let (b, _) = b.as_chunks::<2>();
    for (a, b) in a.iter().zip(b) {
        let b = [load(&b[0]), load(&b[1])];
        for r in 0..R {
            let a = _mm512_set1_ps(a[r]);
            tile[r][0] = _mm512_fmadd_ps(a, b[0], tile[r][0]);
            tile[r][1] = _mm512_fmadd_ps(a, b[1], tile[r][1]);
        }
    }
    tile.map(|row| row.map(store))
}
// ANCHOR_END: intrinsics

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
fn load(x: &[f32; 16]) -> __m512 {
    // SAFETY: the array has the 16 floats that are read.
    unsafe { _mm512_loadu_ps(x.as_ptr()) }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn store(x: __m512) -> [f32; 16] {
    // SAFETY: both types have 64 bytes, and all bits make floats.
    unsafe { std::mem::transmute(x) }
}
