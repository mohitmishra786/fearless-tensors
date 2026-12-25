//! Exercise 2. One word too many.
//!
//! Each word collects the numbers of the words that it may see: itself
//! and all words before it. `scores` has a row for each word that asks
//! and a column for each word that is asked. The function sets the
//! scores that nobody may use to minus infinity.
//!
//! Fails with: sees the future

use tensor::{Cpu, Tensor, TensorError};

/// What each word collects
pub fn collect(
    scores: &mut Tensor<f32>,
    values: &[f32],
) -> Result<Vec<f32>, TensorError> {
    let mut all = Vec::new();
    let mut rows = scores.view_mut();
    for n in 0..values.len() {
        let row = rows.row_mut(&[n])?;
        for (i, score) in row.iter_mut().enumerate() {
            if i > n + 1 {
                *score = f32::NEG_INFINITY;
            }
        }
        Cpu::detect().softmax(row);
        all.push(row.iter().zip(values).map(|(s, v)| s * v).sum());
    }
    Ok(all)
}
