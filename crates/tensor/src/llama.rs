//! The file format of the program `llama2.c`: seven integers, and then
//! the weights.
#![forbid(unsafe_code)]

use crate::file::{floats, product};
use crate::{FileError, Tensor};

// ANCHOR: config
/// The sizes of a model, from the header of its file. They are
/// positive, and they fit together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// Numbers that stand for one word
    pub dim: usize,
    /// The larger size inside of each layer
    pub hidden: usize,
    /// How many layers there are
    pub layers: usize,
    /// Heads of the attention. They share `dim` evenly.
    pub heads: usize,
    /// Heads for keys and values. They share `heads` evenly.
    pub kv_heads: usize,
    /// Words in the vocabulary
    pub words: usize,
    /// If the scores use the same matrix as the words
    pub shared: bool,
    /// The longest text
    pub positions: usize,
}
// ANCHOR_END: config

/// The bytes of the header
const HEADER: usize = 7 * 4;

impl Config {
    // ANCHOR: parse
    /// Read the header, and believe nothing in it.
    pub fn parse(file: &[u8]) -> Result<Config, FileError> {
        let short =
            FileError::Length { needed: HEADER, found: file.len() };
        let header = file.first_chunk::<HEADER>().ok_or(short)?;
        let (fields, _) = header.as_chunks::<4>();
        let field = |i: usize, name| {
            let value = i32::from_le_bytes(fields[i]);
            // Only the number of words has a meaning for its sign.
            let sign = if i == 5 { value.signum() } else { 1 };
            match usize::try_from(value.saturating_mul(sign)) {
                Ok(size) if size > 0 => Ok(size),
                _ => {
                    let value = value.into();
                    Err(FileError::Field { name, value })
                }
            }
        };
        let config = Config {
            dim: field(0, "dim")?,
            hidden: field(1, "hidden_dim")?,
            layers: field(2, "n_layers")?,
            heads: field(3, "n_heads")?,
            kv_heads: field(4, "n_kv_heads")?,
            words: field(5, "vocab_size")?,
            shared: i32::from_le_bytes(fields[5]) > 0,
            positions: field(6, "seq_len")?,
        };
        config.check()
    }
    // ANCHOR_END: parse

    // ANCHOR: check
    fn check(self) -> Result<Config, FileError> {
        let wrong = |name, value: usize| {
            Err(FileError::Field { name, value: value as i64 })
        };
        let even = self.dim.is_multiple_of(self.heads)
            && self.head().is_multiple_of(2);
        if !even {
            return wrong("n_heads", self.heads);
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return wrong("n_kv_heads", self.kv_heads);
        }
        Ok(self)
    }
    // ANCHOR_END: check

    /// Numbers for each head, or 0 if there is no head
    pub fn head(&self) -> usize {
        self.dim.checked_div(self.heads).unwrap_or(0)
    }
}

// ANCHOR: weights
/// All weights of a model. A matrix has a row for each of its results.
/// If a tensor has three dimensions, the first one is the layer.
pub struct Weights {
    /// A row of `dim` numbers for each word
    pub embedding: Tensor<f32>,
    /// Weights of the norm before the attention, by layer
    pub attention_norm: Tensor<f32>,
    /// The matrices of the attention: queries, keys, values, output
    pub attention: [Tensor<f32>; 4],
    /// Weights of the norm before the hidden part, by layer
    pub hidden_norm: Tensor<f32>,
    /// The matrices of the hidden part
    pub hidden: [Tensor<f32>; 3],
    /// Weights of the last norm
    pub last_norm: Tensor<f32>,
    /// From the last numbers to a score for each word. If there is
    /// none, `embedding` is used.
    pub scores: Option<Tensor<f32>>,
}
// ANCHOR_END: weights

// ANCHOR: shapes
/// The shapes of all tensors, in the order of the file
fn shapes(c: &Config) -> [Vec<usize>; 13] {
    let (n, dim, hidden) = (c.layers, c.dim, c.hidden);
    let kv = c.kv_heads * c.head();
    [
        vec![c.words, dim],
        vec![n, dim],
        vec![n, dim, dim],
        vec![n, kv, dim],
        vec![n, kv, dim],
        vec![n, dim, dim],
        vec![n, dim],
        vec![n, hidden, dim],
        vec![n, dim, hidden],
        vec![n, hidden, dim],
        vec![dim],
        // Two tables that nobody uses any more
        vec![2, c.positions, c.head() / 2],
        vec![if c.shared { 0 } else { c.words }, dim],
    ]
}
// ANCHOR_END: shapes

// ANCHOR: load
/// Read a whole file. Before any memory is asked for, the sizes from
/// the header are compared with the length of the file.
pub fn load(file: &[u8]) -> Result<(Config, Weights), FileError> {
    let config = Config::parse(file)?;
    let shapes = shapes(&config);
    let mut needed = HEADER;
    for shape in &shapes {
        let bytes = product(shape)?.checked_mul(4);
        let sum = bytes.and_then(|bytes| needed.checked_add(bytes));
        needed = sum.ok_or(FileError::TooLarge)?;
    }
    if needed != file.len() {
        return Err(FileError::Length { needed, found: file.len() });
    }
    // ANCHOR_END: load

    // ANCHOR: load_rest
    let mut rest = &file[HEADER..];
    let mut shapes = shapes.iter();
    let mut next = || {
        let shape = shapes.next().expect("13 shapes, 13 calls");
        let (now, later) = rest.split_at(4 * product(shape)?);
        rest = later;
        floats(shape, now)
    };
    let weights = Weights {
        embedding: next()?,
        attention_norm: next()?,
        attention: [next()?, next()?, next()?, next()?],
        hidden_norm: next()?,
        hidden: [next()?, next()?, next()?],
        last_norm: next()?,
        scores: {
            next()?;
            let scores = next()?;
            (!config.shared).then_some(scores)
        },
    };
    Ok((config, weights))
}
// ANCHOR_END: load_rest
