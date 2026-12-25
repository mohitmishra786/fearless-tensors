//! Chapter 15. Attention for three words, and a layer with random
//! weights.
#![forbid(unsafe_code)]

use tensor::llama::{self, Config, Weights};
use tensor::testing::{Rng, llama_file};
use tensor::{Cpu, FileError, Tensor, TensorError};

// ANCHOR: look
/// What a word collects: the values of all words, each multiplied by
/// how well its key fits the query.
pub fn look<const N: usize>(
    query: [f32; N],
    keys: &[[f32; N]],
    values: &[[f32; N]],
) -> [f32; N] {
    let dot = |x: [f32; N], y: [f32; N]| -> f32 {
        x.iter().zip(y).map(|(x, y)| x * y).sum()
    };
    let mut scores: Vec<f32> =
        keys.iter().map(|&key| dot(query, key)).collect();
    Cpu::detect().softmax(&mut scores);
    let mut sum = [0.0; N];
    for (score, value) in scores.iter().zip(values) {
        for (sum, value) in sum.iter_mut().zip(value) {
            *sum += score * value;
        }
    }
    sum
}
// ANCHOR_END: look

/// The sizes of the model of chapter 16, but with one layer and a small
/// vocabulary
pub const SMALL: Config = Config {
    dim: 288,
    hidden: 768,
    layers: 1,
    heads: 6,
    kv_heads: 6,
    words: 300,
    shared: true,
    positions: 256,
};

/// A model with random weights. They have about the size of real ones.
pub fn random(c: &Config) -> Result<Weights, FileError> {
    let fields = [
        c.dim,
        c.hidden,
        c.layers,
        c.heads,
        c.kv_heads,
        c.words,
        c.positions,
    ];
    let mut header = fields.map(|n| n as i32);
    if !c.shared {
        header[5] = -header[5]; // the scores have their own matrix
    }
    let kv = c.kv_heads * c.head();
    let layer =
        2 * c.dim + 2 * c.dim * (c.dim + kv) + 3 * c.dim * c.hidden;
    let count = c.words * c.dim
        + c.layers * layer
        + c.dim
        + c.positions * c.head()
        + usize::from(!c.shared) * c.words * c.dim;
    let mut file = llama_file(header, count);
    let mut rng = Rng::new(15);
    for number in file[28..].as_chunks_mut::<4>().0 {
        *number = (0.1 * rng.unit()).to_le_bytes();
    }
    let (_, weights) = llama::load(&file)?;
    Ok(weights)
}

// ANCHOR: split
/// Fill the rows from `used` on with copies of the row before them.
pub fn repeat_last(
    keys: &mut Tensor<f32>,
    used: usize,
) -> Result<(), TensorError> {
    let last = used.checked_sub(1).ok_or(TensorError::OutOfRange)?;
    let (past, mut now) = keys.view_mut().split_at(0, used)?;
    let past = past.view()?;
    for i in 0..now.shape()[0] {
        now.row_mut(&[i])?.copy_from_slice(past.row(&[last])?);
    }
    Ok(())
}
// ANCHOR_END: split
