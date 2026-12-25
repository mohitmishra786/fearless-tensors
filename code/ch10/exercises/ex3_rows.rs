//! Exercise 3. Fair shares.
//!
//! Divide `rows` rows between `threads` threads. A thread works in tiles
//! of `tile` rows, and a part of a tile costs as much as a whole one. The
//! shares may differ by one tile at most, and only one share may end
//! inside of a tile.
//!
//! This version rounds down and gives everything that is left to the last
//! thread.
//!
//! Fails with: one thread has

pub fn shares(rows: usize, threads: usize, tile: usize) -> Vec<usize> {
    let each = rows / tile / threads * tile;
    let mut shares = vec![each; threads];
    shares[threads - 1] = rows - each * (threads - 1);
    shares
}
