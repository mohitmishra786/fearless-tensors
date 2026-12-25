//! Exercise 3. An iterator over the rows of a matrix, for writing.
//!
//! `next` gets `&mut self`, and `split_at` needs the view by value. So
//! the view has to leave the struct for a moment, and an `Option` is
//! the place that can be empty meanwhile. The rows below go back in.
//!
//! A common wrong answer calls `reborrow` instead of `take`. It does
//! not compile: the row would borrow from the iterator, for a shorter
//! time than 'a, and the caller could call `next` again while it still
//! has the row.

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
        let (row, below) = rest.split_at(0, 1).ok()?;
        self.rest = Some(below);
        Some(row)
    }
}
