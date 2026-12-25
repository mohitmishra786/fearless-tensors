//! Chapter 11. The products of the other libraries are in
//! `crates/compare`.
#![forbid(unsafe_code)]

use tensor::{TensorError, ViewMut};

/// The tile of our kernel for AVX2
pub type Tile = [[f32; 16]; 6];

// ANCHOR: by_view
/// Add a tile to c. Each row is found in the view.
pub fn add_by_view(
    c: &mut ViewMut<'_, f32>,
    i: usize,
    j: usize,
    tile: &Tile,
) -> Result<(), TensorError> {
    let (m, n) = (c.shape()[0], c.shape()[1]);
    let columns = 16.min(n - j);
    for (i, sums) in (i..m).zip(tile) {
        let to = &mut c.row_mut(&[i])?[j..];
        let sums = &sums[..columns];
        to.iter_mut().zip(sums).for_each(|(c, x)| *c += x);
    }
    Ok(())
}
// ANCHOR_END: by_view

/// Add a tile to a few rows with `n` elements, in one slice.
pub fn add_by_slices(
    rows: &mut [f32],
    n: usize,
    j: usize,
    tile: &Tile,
) {
    for (row, sums) in rows.chunks_mut(n).zip(tile) {
        if let Some(to) = row[j..].first_chunk_mut::<16>() {
            for j in 0..16 {
                to[j] += sums[j];
            }
        } else {
            let to = row[j..].iter_mut().zip(sums);
            to.for_each(|(c, x)| *c += x);
        }
    }
}
