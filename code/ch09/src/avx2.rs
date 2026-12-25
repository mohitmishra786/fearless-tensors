//! The kernel with intrinsics of AVX2 and FMA.
#![allow(unsafe_code)]

use crate::arrays::Tile;
use ch08::avx2::{load, store};
use std::arch::x86_64::*;

// ANCHOR: tile
/// The product of two panels
///
/// # Safety
/// The processor has AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
pub fn tile<const V: usize, const R: usize>(
    a: &[f32],
    b: &[f32],
) -> Tile<8, V, R> {
    let mut sums = [[_mm256_setzero_ps(); V]; R];
    let (a, _) = a.as_chunks::<R>();
    let (b, _) = b.as_chunks::<8>();
    let (b, _) = b.as_chunks::<V>();
    for (a, b) in a.iter().zip(b) {
        for r in 0..R {
            let x = _mm256_set1_ps(a[r]);
            for v in 0..V {
                sums[r][v] =
                    _mm256_fmadd_ps(x, load(&b[v]), sums[r][v]);
            }
        }
    }
    let mut tile = [[[0.0; 8]; V]; R];
    for r in 0..R {
        for v in 0..V {
            store(sums[r][v], &mut tile[r][v]);
        }
    }
    tile
}
// ANCHOR_END: tile
