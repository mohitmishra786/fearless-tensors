//! Views that read: a borrowed buffer and a layout.
#![forbid(unsafe_code)]

use crate::{Layout, TensorError, layout::outside};
use std::fmt;
use std::ops::{Index, Range};

// ANCHOR: view
/// Elements that belong to somebody else, for reading.
pub struct View<'a, T> {
    data: &'a [T],
    layout: Layout,
}

impl<'a, T> View<'a, T> {
    /// Look at `data` through a layout. Every position must be inside.
    pub fn new(
        data: &'a [T],
        layout: Layout,
    ) -> Result<View<'a, T>, TensorError> {
        if layout.needs() > data.len() {
            return Err(TensorError::OutOfRange);
        }
        Ok(View { data, layout })
    }
    // ANCHOR_END: view

    /// For a layout that is known to fit.
    pub(crate) fn whole(data: &'a [T], layout: Layout) -> View<'a, T> {
        View { data, layout }
    }

    /// The sizes of the dimensions.
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    /// Where the elements are in the buffer.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The buffer that the positions of the layout refer to.
    pub fn data(&self) -> &'a [T] {
        self.data
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.layout.len()
    }

    /// Is there no element at all?
    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    // ANCHOR: operations
    /// Dimensions `a` and `b` change places.
    pub fn transpose(
        &self,
        a: usize,
        b: usize,
    ) -> Result<View<'a, T>, TensorError> {
        let layout = self.layout.transposed(a, b)?;
        Ok(View { data: self.data, layout })
    }
    // ANCHOR_END: operations

    /// The part of dimension `d` in a range.
    pub fn slice(
        &self,
        d: usize,
        range: Range<usize>,
    ) -> Result<View<'a, T>, TensorError> {
        let count = range
            .end
            .checked_sub(range.start)
            .ok_or(TensorError::OutOfRange)?;
        self.step(d, range.start, count, 1)
    }

    /// `count` elements of dimension `d`, from `start`, each `step`
    /// further than the last.
    pub fn step(
        &self,
        d: usize,
        start: usize,
        count: usize,
        step: isize,
    ) -> Result<View<'a, T>, TensorError> {
        let layout = self.layout.stepped(d, start, count, step)?;
        Ok(View { data: self.data, layout })
    }

    /// The same elements in the same order under another shape.
    pub fn reshape(
        &self,
        shape: &[usize],
    ) -> Result<View<'a, T>, TensorError> {
        let layout = self.layout.reshaped(shape)?;
        Ok(View { data: self.data, layout })
    }

    /// The same elements, repeated to fill a larger shape. Sizes of 1
    /// grow, and new dimensions are added at the front.
    pub fn broadcast(
        &self,
        shape: &[usize],
    ) -> Result<View<'a, T>, TensorError> {
        let layout = self.layout.broadcast(shape)?;
        Ok(View { data: self.data, layout })
    }

    /// The element at an index, if it is inside of the shape.
    pub fn get(&self, index: &[usize]) -> Option<&'a T> {
        self.layout.position(index).map(|p| &self.data[p])
    }

    /// One row as a slice, if its elements are neighbours. The index
    /// names all dimensions except for the last.
    pub fn row(&self, index: &[usize]) -> Result<&'a [T], TensorError> {
        Ok(&self.data[self.layout.row(index)?])
    }

    /// All elements in the order of the index.
    pub fn iter(&self) -> impl Iterator<Item = &'a T> + use<'a, T> {
        let (data, layout) = (self.data, self.layout);
        (0..layout.len()).map(move |n| &data[layout.nth(n)])
    }
}

// ANCHOR: copy
impl<T> Clone for View<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for View<'_, T> {}
// ANCHOR_END: copy

impl<T, const N: usize> Index<[usize; N]> for View<'_, T> {
    type Output = T;

    fn index(&self, index: [usize; N]) -> &T {
        match self.layout.position(&index) {
            Some(p) => &self.data[p],
            None => outside(&index, &self.layout),
        }
    }
}

impl<T: fmt::Display> fmt::Display for View<'_, T> {
    /// One line for each row, and an empty line between matrices. The
    /// width and the precision of the format apply to every element.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shape = self.shape();
        let columns = shape.last().copied().unwrap_or(1).max(1);
        let rows = shape.iter().rev().nth(1).copied().unwrap_or(1);
        for (n, element) in self.iter().enumerate() {
            if n > 0 && n % columns == 0 {
                writeln!(f)?;
                if (n / columns).is_multiple_of(rows) {
                    writeln!(f)?;
                }
            } else if n > 0 {
                write!(f, " ")?;
            }
            element.fmt(f)?;
        }
        Ok(())
    }
}
