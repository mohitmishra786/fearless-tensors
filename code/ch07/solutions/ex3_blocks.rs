//! Exercise 3. Choose the blocks from the sizes of the caches.
//!
//! A panel of `b` has `depth * nr` floats of 4 bytes. The block of `a` has
//! `rows * depth` floats. Both follow from a division, rounded down.
//!
//! The common mistake is the one of the starter: it counts elements where
//! the cache counts bytes, and forgets the half. The other half is for the
//! panel of `a`, the tile of `c` and whatever else the program touches.

/// The depth and the rows of a block, for caches of `l1` and `l2` bytes
/// and tiles of `mr` rows and `nr` columns. A panel of `b` takes at most
/// half of L1, and the packed block of `a` at most half of L2. The depth
/// is a multiple of 8, and the rows are a multiple of `mr`.
pub fn blocks(
    [l1, l2]: [usize; 2],
    [mr, nr]: [usize; 2],
) -> (usize, usize) {
    let float = size_of::<f32>();
    let depth = l1 / 2 / (nr * float) / 8 * 8;
    let rows = l2 / 2 / (depth * float) / mr * mr;
    (depth, rows)
}
