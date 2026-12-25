//! `take(rows)` ends the outer loop, and the slice `row[..columns]` ends
//! the inner one. `zip` then stops at the shorter side.
//!
//! The common wrong answer cuts only the columns. Then the test with a
//! block of 4 rows finds two rows too many.

pub fn add_tile(
    tile: &[[f32; 16]; 6],
    c: &mut [f32],
    stride: usize,
    rows: usize,
    columns: usize,
) {
    assert!(rows <= 6 && columns <= 16);
    for (row, c) in tile.iter().zip(c.chunks_mut(stride)).take(rows) {
        for (c, x) in c.iter_mut().zip(&row[..columns]) {
            *c += x;
        }
    }
}
