//! Exercise 2. Find the read past an edge.
//!
//! The function adds up `width` columns of a matrix, from column `first`
//! on, without checks in the loop. The matrix has rows of `n` elements.
//!
//! Fails with: unsafe precondition(s) violated

pub fn panel_sum(
    x: &[f32],
    n: usize,
    first: usize,
    width: usize,
) -> f32 {
    assert!(n > 0 && x.len().is_multiple_of(n));
    let mut sum = 0.0;
    for i in 0..x.len() / n {
        for j in first..first + width {
            // SAFETY: i is less than the number of rows.
            sum += unsafe { x.get_unchecked(i * n + j) };
        }
    }
    sum
}
