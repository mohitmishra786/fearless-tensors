//! Exercise 3. The sum of each column, without walking down a column.
//!
//! Fails with: too many misses

#![allow(clippy::needless_range_loop)]

use ch06::cache::Traced;

/// `x` has rows of `columns` elements, and `sums` has one element for
/// each column.
pub fn column_sums(columns: usize, x: &Traced, sums: &mut [f32]) {
    let rows = x.data().len() / columns;
    for j in 0..columns {
        for i in 0..rows {
            sums[j] += x.get(i * columns + j);
        }
    }
}
