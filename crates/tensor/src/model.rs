//! A whole language model: tokens in, a score for each token out.
#![forbid(unsafe_code)]

use crate::llama::{Config, Weights};
use crate::transformer::{Cache, Layer, Matrix};
use crate::{Cpu, Tensor, TensorError, View};
use std::ops::Range;

// ANCHOR: rows
/// A matrix whose rows can be used one by one or in groups
pub trait Rows: Matrix {
    /// Only these rows
    fn part(self, rows: Range<usize>) -> Result<Self, TensorError>;

    /// Write row `i` to `to`.
    fn copy_row(
        self,
        i: usize,
        to: &mut [f32],
    ) -> Result<(), TensorError>;
}
// ANCHOR_END: rows

impl Rows for View<'_, f32> {
    fn part(self, rows: Range<usize>) -> Result<Self, TensorError> {
        self.slice(0, rows)
    }

    fn copy_row(
        self,
        i: usize,
        to: &mut [f32],
    ) -> Result<(), TensorError> {
        let row = self.row(&[i])?;
        let (expected, found) = (row.len(), to.len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        to.copy_from_slice(row);
        Ok(())
    }
}

// ANCHOR: model
/// All weights of a model, with matrices of any kind
pub struct Model<'a, M> {
    config: Config,
    /// A row for each token
    embedding: M,
    layers: Vec<Layer<'a, M>>,
    last_norm: &'a [f32],
    /// If there is none, the embedding is used again.
    scores: Option<M>,
}
// ANCHOR_END: model

impl Weights {
    /// The model with these weights. The sizes must be the ones that
    /// were read from the same file.
    pub fn model(
        &self,
        config: &Config,
    ) -> Result<Model<'_, View<'_, f32>>, TensorError> {
        let layers = (0..config.layers).map(|i| self.layer(i));
        Ok(Model {
            config: *config,
            embedding: self.embedding.view(),
            layers: layers.collect::<Result<_, _>>()?,
            last_norm: self.last_norm.as_slice(),
            scores: self.scores.as_ref().map(Tensor::view),
        })
    }
}

impl<'a, M> Model<'a, M> {
    /// The sizes of the model
    pub fn config(&self) -> &Config {
        &self.config
    }

    // ANCHOR: map
    /// The same model, with every matrix changed by `f`
    pub fn map<'b, N>(
        &'b self,
        f: impl Fn(&'b M) -> Result<N, TensorError>,
    ) -> Result<Model<'b, N>, TensorError> {
        let layers = self.layers.iter().map(|layer| layer.map(&f));
        Ok(Model {
            config: self.config,
            embedding: f(&self.embedding)?,
            layers: layers.collect::<Result<_, _>>()?,
            last_norm: self.last_norm,
            scores: self.scores.as_ref().map(&f).transpose()?,
        })
    }
    // ANCHOR_END: map
}

impl<M: Rows> Model<'_, M> {
    // ANCHOR: read
    /// Read some tokens. `scores` gets a number for each token that
    /// could be the next one.
    pub fn read(
        &self,
        cpu: Cpu,
        text: &mut Text,
        tokens: &[usize],
        scores: &mut Tensor<f32>,
    ) -> Result<(), TensorError> {
        let c = &self.config;
        let (expected, found) = (self.layers.len(), text.caches.len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        let mut x = Tensor::zeros(&[tokens.len(), c.dim])?;
        let mut rows = x.view_mut();
        for (i, &token) in tokens.iter().enumerate() {
            self.embedding.copy_row(token, rows.row_mut(&[i])?)?;
        }
        for (layer, cache) in self.layers.iter().zip(&mut text.caches) {
            layer.forward(cpu, c, cache, &mut x)?;
        }
        // Only the last token has to say what comes next.
        let last = tokens.len().checked_sub(1);
        let last = last.ok_or(TensorError::OutOfRange)?;
        cpu.rms_norm(x.view_mut().row_mut(&[last])?, self.last_norm)?;
        let x = x.view().slice(0, last..last + 1)?;
        let matrix = self.scores.unwrap_or(self.embedding);
        matrix.times(cpu, x, scores.view_mut())
    }
    // ANCHOR_END: read
}

// ANCHOR: text
/// What a model remembers of one text: a cache for each layer
pub struct Text {
    caches: Vec<Cache>,
}

impl Text {
    /// A text without words, for a model with these sizes
    pub fn new(c: &Config) -> Result<Text, TensorError> {
        let caches = (0..c.layers).map(|_| Cache::new(c));
        Ok(Text { caches: caches.collect::<Result<_, _>>()? })
    }

    /// Keep the first `words` words and forget the others.
    pub fn back_to(&mut self, words: usize) {
        self.caches.iter_mut().for_each(|c| c.back_to(words));
    }
}
// ANCHOR_END: text

impl Text {
    /// How many tokens the model has read
    pub fn used(&self) -> usize {
        self.caches.first().map_or(0, Cache::used)
    }
}

// ANCHOR: story
/// The tokens that a model writes after a prompt. Each one is
/// calculated when somebody asks for it.
pub struct Story<'m, 'a, M, F> {
    model: &'m Model<'a, M>,
    cpu: Cpu,
    text: Text,
    /// What the model has not read yet
    unread: Vec<usize>,
    scores: Tensor<f32>,
    choose: F,
}
// ANCHOR_END: story

impl<'a, M: Rows> Model<'a, M> {
    /// Go on after `prompt`, which has to fit into the cache. `choose`
    /// gets the scores of all tokens and returns the next one.
    pub fn story<F: FnMut(&mut [f32]) -> usize>(
        &self,
        cpu: Cpu,
        prompt: &[usize],
        choose: F,
    ) -> Result<Story<'_, 'a, M, F>, TensorError> {
        if prompt.is_empty() || prompt.len() > self.config.positions {
            return Err(TensorError::OutOfRange);
        }
        Ok(Story {
            model: self,
            cpu,
            text: Text::new(&self.config)?,
            unread: prompt.to_vec(),
            scores: Tensor::zeros(&[1, self.config.words])?,
            choose,
        })
    }
}

// ANCHOR: next
impl<M, F> Iterator for Story<'_, '_, M, F>
where
    M: Rows,
    F: FnMut(&mut [f32]) -> usize,
{
    type Item = Result<usize, TensorError>;

    fn next(&mut self) -> Option<Self::Item> {
        let words = self.text.used() + self.unread.len();
        if self.unread.is_empty() || words > self.model.config.positions
        {
            return None;
        }
        let Story { model, cpu, text, unread, scores, choose } = self;
        let result = model.read(*cpu, text, unread, scores);
        unread.clear();
        Some(result.map(|()| {
            let token = choose(scores.as_mut_slice());
            unread.push(token);
            token
        }))
    }
}
// ANCHOR_END: next

// ANCHOR: largest
/// The place of the largest number. Of equal ones, the first counts.
pub fn largest(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &number) in x.iter().enumerate() {
        if number > x[best] {
            best = i;
        }
    }
    best
}
// ANCHOR_END: largest
