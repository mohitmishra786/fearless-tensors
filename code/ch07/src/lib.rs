//! Steps on the way to the packed product, and ways to fill a buffer.
#![deny(unsafe_code)]

pub mod fill;

// ANCHOR: blocked
/// c += a * b for n x n matrices in the order of chapter 6, on blocks
/// of `b` with `depth` rows and `width` columns.
pub fn blocked(
    n: usize,
    [depth, width]: [usize; 2],
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    for p0 in (0..n).step_by(depth) {
        for j0 in (0..n).step_by(width) {
            let columns = j0..n.min(j0 + width);
            for i in 0..n {
                let c = &mut c[i * n..][columns.clone()];
                for p in p0..n.min(p0 + depth) {
                    let factor = a[i * n + p];
                    let b = &b[p * n..][columns.clone()];
                    for (c, b) in c.iter_mut().zip(b) {
                        *c += factor * b;
                    }
                }
            }
        }
    }
}
// ANCHOR_END: blocked

pub const MR: usize = 4;
pub const NR: usize = 8;

// ANCHOR: tiles
/// c += a * b in tiles of 4 x 8 elements, without a copy. `n` has to be
/// a multiple of 8.
pub fn tiles(
    n: usize,
    [rows, depth]: [usize; 2],
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    assert!(n.is_multiple_of(NR) && rows.is_multiple_of(MR));
    for p in (0..n).step_by(depth) {
        let depth = depth.min(n - p);
        for i0 in (0..n).step_by(rows) {
            for j in (0..n).step_by(NR) {
                for i in (i0..n.min(i0 + rows)).step_by(MR) {
                    let (a, b) = (&a[i * n + p..], &b[p * n + j..]);
                    let tile = tile(n, depth, a, b);
                    for (r, tile) in tile.iter().enumerate() {
                        let c = &mut c[(i + r) * n + j..][..NR];
                        c.iter_mut()
                            .zip(tile)
                            .for_each(|(c, t)| *c += t);
                    }
                }
            }
        }
    }
}
// ANCHOR_END: tiles

// ANCHOR: tile
/// The product of 4 rows of `a` and 8 columns of `b`, read where they
/// are. Both matrices have rows of `n` elements.
#[inline(never)]
fn tile(
    n: usize,
    depth: usize,
    a: &[f32],
    b: &[f32],
) -> [[f32; NR]; MR] {
    let mut tile = [[0.0; NR]; MR];
    let a: [&[f32]; MR] = std::array::from_fn(|i| &a[i * n..][..depth]);
    for (p, b) in b.chunks(n).take(depth).enumerate() {
        let b = *b.first_chunk::<NR>().expect("a whole tile");
        let a = [a[0][p], a[1][p], a[2][p], a[3][p]];
        for (row, a) in tile.iter_mut().zip(a) {
            for (t, b) in row.iter_mut().zip(b) {
                *t += a * b;
            }
        }
    }
    tile
}
// ANCHOR_END: tile
