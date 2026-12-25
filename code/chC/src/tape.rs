//! A tape that remembers every step, and walks back over it.

use crate::{T, Weights, product, sum_rows, tanh};
use tensor::{Tensor, TensorError, update};

// ANCHOR: tape
/// The number of a node. It borrows nothing, so it can be copied.
#[derive(Clone, Copy, Debug)]
pub struct Var(usize);

/// How a value was calculated
#[derive(Clone, Copy)]
enum Step {
    Given,
    Product(Var, Var),
    Sum(Var, Var),
    Tanh(Var),
    Loss(Var, Var),
}

struct Node {
    value: T,
    step: Step,
}

/// All values of a calculation, in the order in which they were made
#[derive(Default)]
pub struct Tape {
    nodes: Vec<Node>,
}
// ANCHOR_END: tape

// ANCHOR: steps
impl Tape {
    fn push(&mut self, value: T, step: Step) -> Var {
        self.nodes.push(Node { value, step });
        Var(self.nodes.len() - 1)
    }

    /// A value that comes from outside
    pub fn given(&mut self, value: T) -> Var {
        self.push(value, Step::Given)
    }

    /// The value of a node
    pub fn value(&self, v: Var) -> &T {
        &self.nodes[v.0].value
    }

    /// a * b
    pub fn product(
        &mut self,
        a: Var,
        b: Var,
    ) -> Result<Var, TensorError> {
        let c = product(self.value(a).view(), self.value(b).view())?;
        Ok(self.push(c, Step::Product(a, b)))
    }
    // ANCHOR_END: steps

    /// a + b, where `b` may have a single row for all rows of `a`
    pub fn sum(&mut self, a: Var, b: Var) -> Result<Var, TensorError> {
        let mut c = self.value(a).clone();
        update(c.view_mut(), self.value(b).view(), |a, b| a + b)?;
        Ok(self.push(c, Step::Sum(a, b)))
    }

    /// The function `tanh` of each element
    pub fn tanh(&mut self, a: Var) -> Result<Var, TensorError> {
        let mut c = self.value(a).clone();
        c.as_mut_slice().iter_mut().for_each(|x| *x = tanh(*x));
        Ok(self.push(c, Step::Tanh(a)))
    }

    /// The mean of the squared errors, as a matrix with one element
    pub fn loss(
        &mut self,
        y: Var,
        want: Var,
    ) -> Result<Var, TensorError> {
        let loss = crate::loss(self.value(y), self.value(want));
        let loss = Tensor::from_slice(&[1, 1], &[loss])?;
        Ok(self.push(loss, Step::Loss(y, want)))
    }

    // ANCHOR: backward
    /// How `last` changes with the value of each node. `None` if it
    /// does not depend on it.
    pub fn backward(
        &self,
        last: Var,
    ) -> Result<Vec<Option<T>>, TensorError> {
        let mut all = vec![None; self.nodes.len()];
        all[last.0] = Some(Tensor::from_slice(&[1, 1], &[1.0])?);
        for (n, node) in self.nodes.iter().enumerate().rev() {
            // A step only uses nodes that were there before it.
            let (before, rest) = all.split_at_mut(n);
            if let Some(d) = &rest[0] {
                self.back(node, d, before)?;
            }
        }
        Ok(all)
    }
    // ANCHOR_END: backward

    // ANCHOR: back
    /// Pass the gradient `d` of a node on to what it was made of.
    fn back(
        &self,
        node: &Node,
        d: &T,
        before: &mut [Option<T>],
    ) -> Result<(), TensorError> {
        let turned = |v| self.value(v).view().transpose(0, 1);
        match node.step {
            Step::Given => {}
            Step::Product(a, b) => {
                add(&mut before[a.0], product(d.view(), turned(b)?)?)?;
                add(&mut before[b.0], product(turned(a)?, d.view())?)?;
            }
            Step::Sum(a, b) => {
                add(&mut before[a.0], d.clone())?;
                let one_row = self.value(b).shape()[0] == 1;
                let d = if one_row { sum_rows(d)? } else { d.clone() };
                add(&mut before[b.0], d)?;
            }
            Step::Tanh(a) => {
                let mut d = d.clone();
                let y = node.value.view();
                update(d.view_mut(), y, |d, y| d * (1.0 - y * y))?;
                add(&mut before[a.0], d)?;
            }
            // ANCHOR_END: back
            Step::Loss(y, want) => {
                let (y, want, to) =
                    (self.value(y), self.value(want), y);
                let n = want.as_slice().len() as f32;
                let scale = d[[0, 0]] * 2.0 / n;
                let mut d = y.clone();
                update(d.view_mut(), want.view(), |y, want| {
                    scale * (y - want)
                })?;
                add(&mut before[to.0], d)?;
            }
        }
        Ok(())
    }
}

// ANCHOR: add
/// A value that was used twice gets two gradients, and we need the sum.
fn add(to: &mut Option<T>, d: T) -> Result<(), TensorError> {
    match to {
        Some(sum) => update(sum.view_mut(), d.view(), |a, b| a + b),
        None => {
            *to = Some(d);
            Ok(())
        }
    }
}
// ANCHOR_END: add

// ANCHOR: network
/// The loss of the network and its gradient, with a tape
pub fn gradient(
    weights: &Weights,
    x: &T,
    want: &T,
) -> Result<(f32, Weights), TensorError> {
    let mut tape = Tape::default();
    let all = weights.each_ref().map(|w| tape.given(w.clone()));
    let [w, b, v, c] = all;
    let (x, want) = (tape.given(x.clone()), tape.given(want.clone()));

    let y = tape.product(x, w)?;
    let y = tape.sum(y, b)?;
    let y = tape.tanh(y)?;
    let y = tape.product(y, v)?;
    let y = tape.sum(y, c)?;
    let loss = tape.loss(y, want)?;

    let mut d = tape.backward(loss)?;
    let mut take =
        |v: Var| d[v.0].take().ok_or(TensorError::OutOfRange);
    let d = [take(w)?, take(b)?, take(v)?, take(c)?];
    Ok((tape.value(loss)[[0, 0]], d))
}
// ANCHOR_END: network
