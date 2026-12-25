//! Functions that treat each element alone.
#![forbid(unsafe_code)]

use crate::{Layout, MAX_DIMS, TensorError, View, ViewMut};

// ANCHOR: line
/// One row of a view, as a loop sees it
#[derive(Clone, Copy)]
enum Line<'a> {
    /// Neighbours, stride 1
    Row(&'a [f32]),
    /// One element again and again, stride 0
    Same(f32),
    /// Any other stride
    Steps(&'a [f32], Layout),
}
// ANCHOR_END: line

impl<'a> Line<'a> {
    /// The row of `v` with this index
    #[inline(always)]
    fn new(
        v: View<'a, f32>,
        index: &[usize],
    ) -> Result<Line<'a>, TensorError> {
        if let Ok(row) = v.row(index) {
            return Ok(Line::Row(row));
        }
        let mut v = v;
        for (d, &i) in index.iter().enumerate() {
            v = v.slice(d, i..i + 1)?;
        }
        Ok(match v.layout().strides() {
            [.., 0] => Line::Same(v.data()[v.layout().offset()]),
            _ => Line::Steps(v.data(), *v.layout()),
        })
    }

    #[inline(always)]
    fn get(&self, n: usize) -> f32 {
        match self {
            Line::Row(row) => row[n],
            Line::Same(x) => *x,
            Line::Steps(data, layout) => data[layout.nth(n)],
        }
    }
}

/// The index of each row: all dimensions except for the last
fn rows(shape: &[usize]) -> impl Iterator<Item = [usize; MAX_DIMS]> {
    let outer = &shape[..shape.len().max(1) - 1];
    let count = outer.iter().product();
    (0..count).map(move |mut n| {
        let mut index = [0; MAX_DIMS];
        for (i, size) in index.iter_mut().zip(outer).rev() {
            *i = n % size;
            n /= size;
        }
        index
    })
}

// ANCHOR: zip_with
/// c = f(a, b) for each element. `a` and `b` are broadcast to the shape
/// of `c`. The rows of `c` must not have gaps.
#[inline(always)]
pub fn zip_with(
    a: View<'_, f32>,
    b: View<'_, f32>,
    mut c: ViewMut<'_, f32>,
    f: impl Fn(f32, f32) -> f32,
) -> Result<(), TensorError> {
    let layout = *c.layout();
    let shape = layout.shape();
    let (a, b) = (a.broadcast(shape)?, b.broadcast(shape)?);
    for index in rows(shape) {
        let index = &index[..shape.len().max(1) - 1];
        let (a, b) = (Line::new(a, index)?, Line::new(b, index)?);
        combine(a, b, c.row_mut(index)?, &f);
    }
    Ok(())
}
// ANCHOR_END: zip_with

// ANCHOR: combine
#[inline(always)]
fn combine(
    a: Line<'_>,
    b: Line<'_>,
    c: &mut [f32],
    f: impl Fn(f32, f32) -> f32,
) {
    match (a, b) {
        (Line::Row(a), Line::Row(b)) => {
            let from = a.iter().zip(b);
            let all = c.iter_mut().zip(from);
            all.for_each(|(c, (&a, &b))| *c = f(a, b));
        }
        (Line::Row(a), Line::Same(b)) => {
            c.iter_mut().zip(a).for_each(|(c, &a)| *c = f(a, b));
        }
        (a, b) => {
            let all = c.iter_mut().enumerate();
            all.for_each(|(n, c)| *c = f(a.get(n), b.get(n)));
        }
    }
}
// ANCHOR_END: combine

// ANCHOR: update
/// c = f(c, b) for each element, in place. The rules are the same.
#[inline(always)]
pub fn update(
    mut c: ViewMut<'_, f32>,
    b: View<'_, f32>,
    f: impl Fn(f32, f32) -> f32,
) -> Result<(), TensorError> {
    let layout = *c.layout();
    let shape = layout.shape();
    let b = b.broadcast(shape)?;
    for index in rows(shape) {
        let index = &index[..shape.len().max(1) - 1];
        let b = Line::new(b, index)?;
        let c = c.row_mut(index)?.iter_mut();
        match b {
            Line::Row(b) => c.zip(b).for_each(|(c, &b)| *c = f(*c, b)),
            Line::Same(b) => c.for_each(|c| *c = f(*c, b)),
            b => c.enumerate().for_each(|(n, c)| *c = f(*c, b.get(n))),
        }
    }
    Ok(())
}
// ANCHOR_END: update
