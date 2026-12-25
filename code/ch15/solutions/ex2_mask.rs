//! Exercise 2, solved. Word `n` may see the words 0 to `n`, so the
//! first one that is hidden is `n + 1`. The starter hid `n + 2` and
//! the words after it. The first word could see the second one.
//!
//! With a slice there is no comparison that can be wrong, and the
//! softmax has less to do. `..=n` reads like the sentence: up to `n`,
//! and `n` too.

use tensor::{Cpu, Tensor, TensorError};

/// What each word collects
pub fn collect(
    scores: &mut Tensor<f32>,
    values: &[f32],
) -> Result<Vec<f32>, TensorError> {
    let mut all = Vec::new();
    let mut rows = scores.view_mut();
    for n in 0..values.len() {
        let seen = &mut rows.row_mut(&[n])?[..=n];
        Cpu::detect().softmax(seen);
        all.push(seen.iter().zip(values).map(|(s, v)| s * v).sum());
    }
    Ok(all)
}
