//! Exercise 1. Pack the transpose of a matrix.
//!
//! Fails with: the panel needs a row of the transpose

/// `x` has rows of `columns` elements. Its transpose goes into panels of
/// `width` columns, one panel behind the other, each one row by row. The
/// last panel is filled up with zeros.
pub fn pack_turned(
    x: &[f32],
    columns: usize,
    width: usize,
) -> Vec<f32> {
    let mut to = Vec::new();
    for rows in x.chunks(columns * width) {
        to.extend_from_slice(rows);
        to.resize(to.len().next_multiple_of(columns * width), 0.0);
    }
    to
}
