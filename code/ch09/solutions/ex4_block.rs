//! The largest multiple of `tile` that is not above `wanted`, and one
//! panel at least. With tiles of 6 rows, blocks of 128 rows calculate 132,
//! which is 3 percent for nothing. Blocks of 126 calculate 126.
//!
//! The common wrong answer rounds up. Then the block may no longer fit
//! into the cache that `wanted` was chosen for.

pub fn calculated(m: usize, block: usize, tile: usize) -> usize {
    let blocks = m / block;
    let rest = m % block;
    let panels = |rows: usize| rows.div_ceil(tile) * tile;
    blocks * panels(block) + panels(rest)
}

pub fn block(wanted: usize, tile: usize) -> usize {
    (wanted / tile).max(1) * tile
}
