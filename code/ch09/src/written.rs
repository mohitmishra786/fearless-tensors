//! Kernels written out by a macro: a statement for each register.
#![forbid(unsafe_code)]

use crate::arrays::Tile;
use std::array::from_fn;

// ANCHOR: macro
/// Add `a * b` to one row of the tile, a statement for each register.
macro_rules! row {
    ($a:expr, $b:ident, $row:expr, ($($v:literal)*)) => {
        let x = $a;
        $($row[$v] = from_fn(|l| x.mul_add($b[$v][l], $row[$v][l]));)*
    };
}

/// A kernel with the given rows and registers, such as (0 1 2) (0 1)
macro_rules! kernel {
    ($name:ident, $V:literal, $R:literal, ($($r:literal)*), $v:tt) => {
        #[inline(always)]
        pub fn $name<const L: usize>(
            a: &[f32],
            b: &[f32],
        ) -> Tile<L, $V, $R> {
            let mut tile = [[[0.0_f32; L]; $V]; $R];
            let (a, _) = a.as_chunks::<$R>();
            let (b, _) = b.as_chunks::<L>();
            let (b, _) = b.as_chunks::<$V>();
            for (a, b) in a.iter().zip(b) {
                $(row!(a[$r], b, tile[$r], $v);)*
            }
            tile
        }
    };
}

kernel!(tile_6x2, 2, 6, (0 1 2 3 4 5), (0 1));
// ANCHOR_END: macro
kernel!(tile_4x1, 1, 4, (0 1 2 3), (0));
kernel!(tile_4x2, 2, 4, (0 1 2 3), (0 1));
kernel!(tile_8x2, 2, 8, (0 1 2 3 4 5 6 7), (0 1));
kernel!(tile_4x3, 3, 4, (0 1 2 3), (0 1 2));
kernel!(tile_8x3, 3, 8, (0 1 2 3 4 5 6 7), (0 1 2));
