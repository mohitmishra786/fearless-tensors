//! One kernel for all shapes, with const generics.
#![forbid(unsafe_code)]

// ANCHOR: tile
/// `V` registers of `L` floats for each of the `R` rows
pub type Tile<const L: usize, const V: usize, const R: usize> =
    [[[f32; L]; V]; R];

/// The product of a panel of `a` with `R` rows and a panel of `b` with
/// `V * L` columns
#[inline(always)]
pub fn tile<const L: usize, const V: usize, const R: usize>(
    a: &[f32],
    b: &[f32],
) -> Tile<L, V, R> {
    let mut tile = [[[0.0_f32; L]; V]; R];
    let (a, _) = a.as_chunks::<R>();
    let (b, _) = b.as_chunks::<L>();
    let (b, _) = b.as_chunks::<V>();
    for (a, b) in a.iter().zip(b) {
        for r in 0..R {
            for v in 0..V {
                tile[r][v] = std::array::from_fn(|l| {
                    a[r].mul_add(b[v][l], tile[r][v][l])
                });
            }
        }
    }
    tile
}
// ANCHOR_END: tile

// ANCHOR: flat
/// The same with `C` columns, and no word about registers
#[inline(always)]
pub fn flat<const C: usize, const R: usize>(
    a: &[f32],
    b: &[f32],
) -> [[f32; C]; R] {
    let mut tile = [[0.0_f32; C]; R];
    let (a, _) = a.as_chunks::<R>();
    let (b, _) = b.as_chunks::<C>();
    for (a, b) in a.iter().zip(b) {
        for r in 0..R {
            for c in 0..C {
                tile[r][c] = a[r].mul_add(b[c], tile[r][c]);
            }
        }
    }
    tile
}
// ANCHOR_END: flat
