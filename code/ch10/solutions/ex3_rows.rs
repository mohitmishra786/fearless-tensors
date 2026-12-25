//! Divide the tiles and not the rows. The first `left` threads get one
//! tile more than the others. Then the shares are turned into rows, and
//! the last tile of all is cut to what is left.
//!
//! The starter gives 1040 rows to 4 threads as 258, 258, 258 and 266. That
//! is not terrible. With 13 rows it is 0, 0, 0 and 13: one thread does
//! everything.

pub fn shares(rows: usize, threads: usize, tile: usize) -> Vec<usize> {
    let tiles = rows.div_ceil(tile);
    let (each, left) = (tiles / threads, tiles % threads);
    let mut rest = rows;
    (0..threads)
        .map(|t| {
            let tiles = each + usize::from(t < left);
            let share = (tiles * tile).min(rest);
            rest -= share;
            share
        })
        .collect()
}
