//! Exercise 3. The sum of each column, without walking down a column.
//!
//! The sums can grow side by side. Then the outer loop goes over the
//! rows, and the inner loop reads one row from left to right. Each line
//! is loaded once and used 16 times.
//!
//! The order of the additions within one column is the same as before,
//! so not even the rounding changes.

use ch06::cache::Traced;

/// `x` has rows of `columns` elements, and `sums` has one element for
/// each column.
pub fn column_sums(columns: usize, x: &Traced, sums: &mut [f32]) {
    let rows = x.data().len() / columns;
    for i in 0..rows {
        for (j, sum) in sums.iter_mut().enumerate() {
            *sum += x.get(i * columns + j);
        }
    }
}
