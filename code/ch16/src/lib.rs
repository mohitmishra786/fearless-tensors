//! Chapter 16. Everything around the model: its files, the first
//! version of its products, and a clock for each matrix.
#![forbid(unsafe_code)]

use std::cell::Cell;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tensor::llama::{self, Config, Weights};
use tensor::model::Rows;
use tensor::tokenizer::Tokenizer;
use tensor::transformer::Matrix;
use tensor::{Cpu, TensorError, View, ViewMut};

/// The five prompts of the comparison with the reference program
pub const PROMPTS: [&str; 5] = [
    "Once upon a time",
    "Lily and Ben went to the park",
    "The old dog was very",
    "One day, a boy named Tom found a key",
    "It was raining, so",
];

/// A file that `tools/fetch-model.sh` has downloaded
pub fn model_file(name: &str) -> Result<Vec<u8>, String> {
    let here = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
    let folder = std::env::var_os("FEARLESS_MODELS");
    let path = folder.map_or(PathBuf::from(here), PathBuf::from);
    std::fs::read(path.join(name)).map_err(|error| {
        format!("{name}: {error}\nTry first: sh tools/fetch-model.sh")
    })
}

// ANCHOR: open
/// The small model of the chapter and its vocabulary
pub struct Files {
    /// The sizes
    pub config: Config,
    /// All weights
    pub weights: Weights,
    /// The pieces of text that it knows
    pub words: Tokenizer,
}

/// Read both files.
pub fn open() -> Result<Files, Box<dyn std::error::Error>> {
    let (config, weights) =
        llama::load(&model_file("stories15M.bin")?)?;
    let words = model_file("tokenizer.bin")?;
    let words = Tokenizer::parse(&words, config.words)?;
    Ok(Files { config, weights, words })
}
// ANCHOR_END: open

// ANCHOR: loops
/// A matrix with the loops of chapter 1
#[derive(Clone, Copy)]
pub struct Loops<'a>(pub View<'a, f32>);

impl Matrix for Loops<'_> {
    fn rows(self) -> usize {
        self.0.shape()[0]
    }

    fn times(
        self,
        _: Cpu,
        x: View<'_, f32>,
        mut to: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        for n in 0..x.shape()[0] {
            for i in 0..self.rows() {
                let mut sum = 0.0;
                for j in 0..x.shape()[1] {
                    sum += self.0[[i, j]] * x[[n, j]];
                }
                to.row_mut(&[n])?[i] = sum;
            }
        }
        Ok(())
    }
}
// ANCHOR_END: loops

impl Rows for Loops<'_> {
    fn part(
        self,
        rows: std::ops::Range<usize>,
    ) -> Result<Self, TensorError> {
        Ok(Loops(self.0.part(rows)?))
    }

    fn copy_row(
        self,
        i: usize,
        to: &mut [f32],
    ) -> Result<(), TensorError> {
        self.0.copy_row(i, to)
    }
}

// ANCHOR: watched
/// A matrix that writes down how long its products take
#[derive(Clone, Copy)]
pub struct Watched<'t, M> {
    /// The matrix that does the work
    pub matrix: M,
    /// The time of all products so far
    pub time: &'t Cell<Duration>,
}

impl<M: Matrix> Matrix for Watched<'_, M> {
    fn rows(self) -> usize {
        self.matrix.rows()
    }

    fn times(
        self,
        cpu: Cpu,
        x: View<'_, f32>,
        to: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        let start = Instant::now();
        let result = self.matrix.times(cpu, x, to);
        self.time.set(self.time.get() + start.elapsed());
        result
    }
}
// ANCHOR_END: watched

impl<M: Rows> Rows for Watched<'_, M> {
    fn part(
        self,
        rows: std::ops::Range<usize>,
    ) -> Result<Self, TensorError> {
        Ok(Watched { matrix: self.matrix.part(rows)?, ..self })
    }

    fn copy_row(
        self,
        i: usize,
        to: &mut [f32],
    ) -> Result<(), TensorError> {
        self.matrix.copy_row(i, to)
    }
}

// ANCHOR: draw
/// Choose a token by chance. A token with twice the share is chosen
/// twice as often. `coin` is a random number from 0 up to 1.
pub fn draw(scores: &mut [f32], temperature: f32, coin: f32) -> usize {
    scores.iter_mut().for_each(|score| *score /= temperature);
    Cpu::detect().softmax(scores);
    let mut sum = 0.0;
    for (token, share) in scores.iter().enumerate() {
        sum += share;
        if coin < sum {
            return token;
        }
    }
    scores.len() - 1 // the shares were rounded, and their sum is not 1
}
// ANCHOR_END: draw

/// A random number from 0 up to 1, but never 1
pub fn coin(rng: &mut tensor::testing::Rng) -> f32 {
    rng.below(1 << 24) as f32 / (1 << 24) as f32
}
