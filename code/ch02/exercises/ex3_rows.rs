//! Exercise 3. An iterator over the rows of a matrix, for writing.
//!
//! Fails with: all three rows

use tensor::ViewMut;

pub struct RowsMut<'a> {
    rest: Option<ViewMut<'a, i32>>,
}

pub fn rows_mut(matrix: ViewMut<'_, i32>) -> RowsMut<'_> {
    RowsMut { rest: Some(matrix) }
}

impl<'a> Iterator for RowsMut<'a> {
    type Item = ViewMut<'a, i32>;

    fn next(&mut self) -> Option<ViewMut<'a, i32>> {
        let rest = self.rest.take()?;
        let (row, _below) = rest.split_at(0, 1).ok()?;
        Some(row)
    }
}
