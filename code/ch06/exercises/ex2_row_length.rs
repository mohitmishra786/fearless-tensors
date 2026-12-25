//! Exercise 2. Choose a better row length: one that does not put a whole
//! column into the same few sets of the cache.
//!
//! Fails with: the column needs more sets

/// The smallest row with room for `columns` elements that is made of
/// whole lines and spreads a column over all sets. A line has `line`
/// elements, and the number of sets is a power of 2.
pub fn row_length(columns: usize, line: usize) -> usize {
    columns.div_ceil(line) * line
}
