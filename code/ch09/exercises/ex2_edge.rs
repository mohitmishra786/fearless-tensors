//! Exercise 2. A tile at the edge.
//!
//! `c` is a matrix with rows of `stride` elements. Add the tile to the
//! `rows` rows and `columns` columns that begin at `c[0]`. At the edge of
//! a matrix these are fewer than the tile has.
//!
//! Fails with: an element outside of the block has changed

pub fn add_tile(
    tile: &[[f32; 16]; 6],
    c: &mut [f32],
    stride: usize,
    rows: usize,
    columns: usize,
) {
    assert!(rows <= 6 && columns <= 16);
    for (row, c) in tile.iter().zip(c.chunks_mut(stride)) {
        for (c, x) in c.iter_mut().zip(row) {
            *c += x;
        }
    }
}
