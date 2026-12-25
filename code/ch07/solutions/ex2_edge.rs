//! Exercise 2. Find the read past an edge.
//!
//! The function adds up `width` columns of a matrix, from column `first`
//! on, without checks in the loop. The matrix has rows of `n` elements.
//!
//! In the last panel, `first + width` can be larger than `n`. Then the
//! loop reads the beginning of the next row, which is a wrong element and
//! still inside of the slice. Only in the last row does it leave the
//! slice. The comment speaks of the rows and says nothing about columns.
//!
//! So a tool that watches memory sees one bad read, and the sum was wrong
//! long before. The solution cuts each row first. Then a slice carries
//! the proof, and `unsafe` is gone.
//!
//! The common wrong answer is a buffer with a few more elements at its
//! end. It silences the tool and keeps the wrong sum.

pub fn panel_sum(
    x: &[f32],
    n: usize,
    first: usize,
    width: usize,
) -> f32 {
    assert!(n > 0 && x.len().is_multiple_of(n));
    let columns = first.min(n)..(first + width).min(n);
    let mut sum = 0.0;
    for row in x.chunks_exact(n) {
        sum += row[columns.clone()].iter().sum::<f32>();
    }
    sum
}
