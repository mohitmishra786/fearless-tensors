//! Exercise 2. Choose a better row length: one that does not put a whole
//! column into the same few sets of the cache.
//!
//! Going down one row moves by `row / line` lines. The number of sets is
//! a power of 2. If the step in lines is odd, then it has no factor in
//! common with the number of sets, and a column visits every set before
//! it comes back to the first. So one more line is enough whenever the
//! number of lines is even.
//!
//! The starter only rounds up to whole lines. For 1024 floats that
//! changes nothing. Adding 8 floats also breaks the pattern, but then
//! the rows no longer start at a line.

/// The smallest row with room for `columns` elements that is made of
/// whole lines and spreads a column over all sets. A line has `line`
/// elements, and the number of sets is a power of 2.
pub fn row_length(columns: usize, line: usize) -> usize {
    let lines = columns.div_ceil(line);
    (lines | 1) * line
}
