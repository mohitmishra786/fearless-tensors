//! Exercise 3. Choose the blocks from the sizes of the caches.
//!
//! Fails with: more than half of a cache

/// The depth and the rows of a block, for caches of `l1` and `l2` bytes
/// and tiles of `mr` rows and `nr` columns. A panel of `b` takes at most
/// half of L1, and the packed block of `a` at most half of L2. The depth
/// is a multiple of 8, and the rows are a multiple of `mr`.
pub fn blocks(
    [l1, l2]: [usize; 2],
    [mr, nr]: [usize; 2],
) -> (usize, usize) {
    let depth = l1 / nr;
    let rows = l2 / depth;
    (depth / 8 * 8, rows / mr * mr)
}
