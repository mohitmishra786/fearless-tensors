//! Exercise 4. Rows that do not divide.
//!
//! The packed product cuts `a` into blocks of rows, and each block into
//! panels of `tile` rows. If a block is not a multiple of `tile`, its last
//! panel is filled up with zeros, in every block.
//!
//! `calculated` says how many rows of tiles the kernel calculates for a
//! matrix with `m` rows. `block` chooses the rows of a block: as many as
//! possible, up to `wanted`, and without such panels in the middle of the
//! matrix. It is never 0.
//!
//! Fails with: 1032 rows are calculated as 1068

pub fn calculated(m: usize, block: usize, tile: usize) -> usize {
    let blocks = m / block;
    let rest = m % block;
    let panels = |rows: usize| rows.div_ceil(tile) * tile;
    blocks * panels(block) + panels(rest)
}

pub fn block(wanted: usize, _tile: usize) -> usize {
    wanted.max(1)
}
