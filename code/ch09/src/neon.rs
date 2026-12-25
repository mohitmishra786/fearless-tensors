//! The kernel with intrinsics of NEON.
#![allow(unsafe_code)]

use crate::arrays::Tile;
use ch08::neon::{load, store};
use std::arch::aarch64::*;

/// The product of two panels
///
/// # Safety
/// The processor has NEON.
#[target_feature(enable = "neon")]
pub fn tile<const V: usize, const R: usize>(
    a: &[f32],
    b: &[f32],
) -> Tile<4, V, R> {
    let mut sums = [[vdupq_n_f32(0.0); V]; R];
    let (a, _) = a.as_chunks::<R>();
    let (b, _) = b.as_chunks::<4>();
    let (b, _) = b.as_chunks::<V>();
    for (a, b) in a.iter().zip(b) {
        for r in 0..R {
            for v in 0..V {
                sums[r][v] = vfmaq_n_f32(sums[r][v], load(&b[v]), a[r]);
            }
        }
    }
    let mut tile = [[[0.0; 4]; V]; R];
    for r in 0..R {
        for v in 0..V {
            store(sums[r][v], &mut tile[r][v]);
        }
    }
    tile
}
