//! The kernels compiled for this processor's registers.
#![allow(unsafe_code)]

use crate::arrays::{self, Tile};
use crate::{intrinsics as simd, written};
use tensor::{Cpu, Level};

/// Floats in one register
pub const L: usize = ch08::wide::LANES;

/// A kernel compiled for AVX2 and FMA, and a safe way to call it. The
/// result is `None` if the processor does not have the instructions.
macro_rules! compiled {
    ($name:ident $([$($n:ident)*])?, $wide:ident, $f:expr, $out:ty) => {
        /// The kernel, compiled for AVX2 and FMA
        ///
        /// # Safety
        /// The processor has AVX2 and FMA.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        pub fn $wide$(<$(const $n: usize),*>)?(
            a: &[f32],
            b: &[f32],
        ) -> $out {
            $f(a, b)
        }

        /// The best that this processor has
        pub fn $name$(<$(const $n: usize),*>)?(
            cpu: Cpu,
            a: &[f32],
            b: &[f32],
        ) -> Option<$out> {
            match cpu.level() {
                Level::Plain => None,
                // SAFETY: a `Cpu` with this level is the proof that the
                // processor has AVX2 and FMA.
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => Some(unsafe {
                    $wide$(::<$($n),*>)?(a, b)
                }),
                _ => Some($f(a, b)),
            }
        }
    };
}

compiled!(tile[V R], tile_avx2, arrays::tile::<L, V, R>, Tile<L, V, R>);
compiled!(flat[C R], flat_avx2, arrays::flat::<C, R>, [[f32; C]; R]);
compiled!(w4x1, w4x1_avx2, written::tile_4x1::<L>, Tile<L, 1, 4>);
compiled!(w4x2, w4x2_avx2, written::tile_4x2::<L>, Tile<L, 2, 4>);
compiled!(w6x2, w6x2_avx2, written::tile_6x2::<L>, Tile<L, 2, 6>);
compiled!(w8x2, w8x2_avx2, written::tile_8x2::<L>, Tile<L, 2, 8>);
compiled!(w4x3, w4x3_avx2, written::tile_4x3::<L>, Tile<L, 3, 4>);
compiled!(w8x3, w8x3_avx2, written::tile_8x3::<L>, Tile<L, 3, 8>);

/// The kernel with intrinsics
pub fn intrinsics<const V: usize, const R: usize>(
    cpu: Cpu,
    a: &[f32],
    b: &[f32],
) -> Option<Tile<L, V, R>> {
    if cpu.level() == Level::Plain {
        return None;
    }
    // SAFETY: any other level is the proof that the processor has the
    // features of this architecture's kernels.
    Some(unsafe { simd::tile::<V, R>(a, b) })
}
