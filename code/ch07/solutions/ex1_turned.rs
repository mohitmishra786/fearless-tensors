//! Exercise 1. Pack the transpose of a matrix.
//!
//! A row of the transpose is a column of `x`. So one panel comes from
//! `width` rows of `x`, and takes the first element of each, then the
//! second of each, and so on.
//!
//! The starter copies the same rows one after the other. All elements are
//! in the right panel, and in the wrong order. It is the packed form of
//! `x` with panels that lie on their side.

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
        for j in 0..columns {
            for i in 0..width {
                to.push(
                    rows.get(i * columns + j).copied().unwrap_or(0.0),
                );
            }
        }
    }
    to
}
