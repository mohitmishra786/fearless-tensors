//! One layer of a transformer, as in the models of `llama2.c`.
#![forbid(unsafe_code)]

use crate::functions::silu;
use crate::llama::{Config, Weights};
use crate::{Cpu, Tensor, TensorError, View, ViewMut, update};

// ANCHOR: trait
/// A matrix of weights. It has a row for each result.
pub trait Matrix: Copy {
    /// How many results it gives
    fn rows(self) -> usize;

    /// Write the product with each row of `x` to the same row of `to`.
    fn times(
        self,
        cpu: Cpu,
        x: View<'_, f32>,
        to: ViewMut<'_, f32>,
    ) -> Result<(), TensorError>;
}
// ANCHOR_END: trait

// ANCHOR: times
impl Matrix for View<'_, f32> {
    fn rows(self) -> usize {
        self.shape().first().copied().unwrap_or(0)
    }

    fn times(
        self,
        cpu: Cpu,
        x: View<'_, f32>,
        mut to: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        for n in 0..fits(self.rows(), &x, &to)? {
            let x = x.row(&[n])?;
            let to = to.row_mut(&[n])?;
            for (i, to) in to.iter_mut().enumerate() {
                *to = cpu.dot(self.row(&[i])?, x)?;
            }
        }
        Ok(())
    }
}
// ANCHOR_END: times

/// Check that `to` has a row for each row of `x`, with a place for each
/// of `rows` results. Return the number of rows of `x`.
pub(crate) fn fits(
    rows: usize,
    x: &View<'_, f32>,
    to: &ViewMut<'_, f32>,
) -> Result<usize, TensorError> {
    let (&[words, _], &[found, width]) = (x.shape(), to.shape()) else {
        let all = [x.shape().len(), to.shape().len()];
        let wrong = all.into_iter().find(|&dims| dims != 2);
        return Err(TensorError::Dimensions(wrong.unwrap_or(2)));
    };
    for (expected, found) in [(words, found), (rows, width)] {
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
    }
    Ok(words)
}

// ANCHOR: layer
/// The weights of one layer, in any kind of matrix
#[derive(Clone, Copy)]
pub struct Layer<'a, M> {
    attention_norm: &'a [f32],
    queries: M,
    keys: M,
    values: M,
    output: M,
    hidden_norm: &'a [f32],
    gate: M,
    down: M,
    up: M,
}
// ANCHOR_END: layer

impl Weights {
    /// The weights of layer `i`
    pub fn layer(
        &self,
        i: usize,
    ) -> Result<Layer<'_, View<'_, f32>>, TensorError> {
        let [queries, keys, values, output] = &self.attention;
        let [gate, down, up] = &self.hidden;
        Ok(Layer {
            attention_norm: self.attention_norm.view().row(&[i])?,
            queries: matrix(queries.view(), i)?,
            keys: matrix(keys.view(), i)?,
            values: matrix(values.view(), i)?,
            output: matrix(output.view(), i)?,
            hidden_norm: self.hidden_norm.view().row(&[i])?,
            gate: matrix(gate.view(), i)?,
            down: matrix(down.view(), i)?,
            up: matrix(up.view(), i)?,
        })
    }
}

/// Matrix `i` of a tensor with three dimensions
fn matrix(
    v: View<'_, f32>,
    i: usize,
) -> Result<View<'_, f32>, TensorError> {
    let &[_, rows, columns] = v.shape() else {
        return Err(TensorError::Dimensions(v.shape().len()));
    };
    v.slice(0, i..i + 1)?.reshape(&[rows, columns])
}

// ANCHOR: cache
/// The keys and values of all words that a layer has seen
pub struct Cache {
    keys: Tensor<f32>,
    values: Tensor<f32>,
    used: usize,
}

impl Cache {
    /// An empty cache with room for the longest text of the model
    pub fn new(c: &Config) -> Result<Cache, TensorError> {
        let row = c.kv_heads.saturating_mul(c.head());
        let shape = [c.positions, row];
        let keys = Tensor::zeros(&shape)?;
        let values = Tensor::zeros(&shape)?;
        Ok(Cache { keys, values, used: 0 })
    }

    /// Keep the first `words` words and forget the others.
    pub fn back_to(&mut self, words: usize) {
        self.used = self.used.min(words);
    }
}
// ANCHOR_END: cache

impl Cache {
    /// How many words it has seen
    pub fn used(&self) -> usize {
        self.used
    }
}

/// w * x[n] for each row of `x`, in a new tensor
fn product(
    cpu: Cpu,
    w: impl Matrix,
    x: View<'_, f32>,
) -> Result<Tensor<f32>, TensorError> {
    let mut to = Tensor::zeros(&[x.shape()[0], w.rows()])?;
    w.times(cpu, x, to.view_mut())?;
    Ok(to)
}

// ANCHOR: rotate
/// Turn each pair of neighbours by an angle that grows with the
/// position. Row 0 has position `start`. The first pair of a head
/// turns fastest.
pub fn rotate(
    mut x: ViewMut<'_, f32>,
    head: usize,
    start: usize,
) -> Result<(), TensorError> {
    let &[words, _] = x.shape() else {
        return Err(TensorError::Dimensions(x.shape().len()));
    };
    if head == 0 || start.checked_add(words).is_none() {
        return Err(TensorError::OutOfRange);
    }
    for n in 0..words {
        for part in x.row_mut(&[n])?.chunks_exact_mut(head) {
            let (pairs, _) = part.as_chunks_mut::<2>();
            for (i, [a, b]) in pairs.iter_mut().enumerate() {
                let speed = (2 * i) as f32 / head as f32;
                let speed = 1.0 / 10000_f32.powf(speed);
                let (sin, cos) = ((start + n) as f32 * speed).sin_cos();
                (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
            }
        }
    }
    Ok(())
}
// ANCHOR_END: rotate

// ANCHOR: heads
/// The same numbers with the shape [heads, words, numbers of a head]
pub fn heads(
    v: View<'_, f32>,
    heads: usize,
) -> Result<View<'_, f32>, TensorError> {
    let &[words, width] = v.shape() else {
        return Err(TensorError::Dimensions(v.shape().len()));
    };
    let size = width.checked_div(heads);
    let size = size.ok_or(TensorError::OutOfRange)?;
    v.reshape(&[words, heads, size])?.transpose(0, 1)
}
// ANCHOR_END: heads

impl<'a, M> Layer<'a, M> {
    // ANCHOR: map
    /// The same layer, with every matrix changed by `f`
    pub(crate) fn map<'b, N>(
        &'b self,
        f: impl Fn(&'b M) -> Result<N, TensorError>,
    ) -> Result<Layer<'b, N>, TensorError> {
        Ok(Layer {
            attention_norm: self.attention_norm,
            queries: f(&self.queries)?,
            keys: f(&self.keys)?,
            values: f(&self.values)?,
            output: f(&self.output)?,
            hidden_norm: self.hidden_norm,
            gate: f(&self.gate)?,
            down: f(&self.down)?,
            up: f(&self.up)?,
        })
    }
    // ANCHOR_END: map
}

impl<M: Matrix> Layer<'_, M> {
    // ANCHOR: attention
    /// Let each new word look at the words before it and at itself.
    fn attention(
        self,
        cpu: Cpu,
        c: &Config,
        cache: &mut Cache,
        x: View<'_, f32>,
    ) -> Result<Tensor<f32>, TensorError> {
        let mut q = product(cpu, self.queries, x)?;
        rotate(q.view_mut(), c.head(), cache.used)?;

        // First we write to the cache.
        let new = cache.used..cache.used + x.shape()[0];
        let k = cache.keys.view_mut().slice(0, new.clone())?;
        self.keys.times(cpu, x, k)?;
        let k = cache.keys.view_mut().slice(0, new.clone())?;
        rotate(k, c.head(), new.start)?;
        let v = cache.values.view_mut().slice(0, new.clone())?;
        self.values.times(cpu, x, v)?;
        cache.used = new.end;

        // From here on we only read it.
        let q = heads(q.view(), c.heads)?;
        let k = heads(cache.keys.view(), c.kv_heads)?;
        let v = heads(cache.values.view(), c.kv_heads)?;
        let mut to = Tensor::zeros(&[x.shape()[0], c.dim])?;
        mix(cpu, new.start, [q, k, v], to.view_mut())?;
        product(cpu, self.output, to.view())
    }
    // ANCHOR_END: attention

    // ANCHOR: hidden
    /// Work on each word alone, with more numbers in between.
    fn hidden(
        self,
        cpu: Cpu,
        x: View<'_, f32>,
    ) -> Result<Tensor<f32>, TensorError> {
        let mut gate = product(cpu, self.gate, x)?;
        let up = product(cpu, self.up, x)?;
        cpu.run(|| {
            update(gate.view_mut(), up.view(), |g, u| silu(g) * u)
        })?;
        product(cpu, self.down, gate.view())
    }
    // ANCHOR_END: hidden

    // ANCHOR: forward
    /// Change each row of `x`, which is a new word. The words before
    /// them are in the cache.
    pub fn forward(
        self,
        cpu: Cpu,
        c: &Config,
        cache: &mut Cache,
        x: &mut Tensor<f32>,
    ) -> Result<(), TensorError> {
        check(c, x)?;
        let y = normed(cpu, x, self.attention_norm)?;
        let y = self.attention(cpu, c, cache, y.view())?;
        update(x.view_mut(), y.view(), |x, y| x + y)?;
        let y = normed(cpu, x, self.hidden_norm)?;
        let y = self.hidden(cpu, y.view())?;
        update(x.view_mut(), y.view(), |x, y| x + y)
    }
    // ANCHOR_END: forward
}

/// Refuse sizes that do not fit together, and an `x` without rows.
fn check(c: &Config, x: &Tensor<f32>) -> Result<(), TensorError> {
    let dims = x.shape().len();
    if dims != 2 {
        return Err(TensorError::Dimensions(dims));
    }
    let shared = c.kv_heads > 0 && c.heads.is_multiple_of(c.kv_heads);
    if !shared || c.head() == 0 {
        return Err(TensorError::OutOfRange);
    }
    Ok(())
}

/// A copy of `x` in which each row has a common size
fn normed(
    cpu: Cpu,
    x: &Tensor<f32>,
    weights: &[f32],
) -> Result<Tensor<f32>, TensorError> {
    let mut y = Tensor::from_slice(x.shape(), x.as_slice())?;
    let mut rows = y.view_mut();
    for n in 0..x.shape()[0] {
        cpu.rms_norm(rows.row_mut(&[n])?, weights)?;
    }
    Ok(y)
}

// ANCHOR: mix
/// Compare each query with the keys it may see. Add up the values.
fn mix(
    cpu: Cpu,
    start: usize,
    [q, k, v]: [View<'_, f32>; 3],
    to: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let &[heads, words, size] = q.shape() else {
        return Err(TensorError::Dimensions(q.shape().len()));
    };
    let share = heads / k.shape()[0]; // heads with the same keys
    let mut to = to.reshape(&[words, heads, size])?;
    let mut scores = vec![0.0; start + words];
    for h in 0..heads {
        for n in 0..words {
            let query = q.row(&[h, n])?;
            let seen = &mut scores[..=start + n]; // the mask
            for (i, score) in seen.iter_mut().enumerate() {
                let key = k.row(&[h / share, i])?;
                *score = cpu.dot(query, key)? / (size as f32).sqrt();
            }
            cpu.softmax(seen);
            let to = to.row_mut(&[n, h])?;
            for (i, &score) in seen.iter().enumerate() {
                add(cpu, score, v.row(&[h / share, i])?, to);
            }
        }
    }
    Ok(())
}
// ANCHOR_END: mix

/// to += a * x
fn add(cpu: Cpu, a: f32, x: &[f32], to: &mut [f32]) {
    cpu.run(|| to.iter_mut().zip(x).for_each(|(to, x)| *to += a * x));
}
