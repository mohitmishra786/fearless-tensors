//! The type that owns the elements.
#![forbid(unsafe_code)]

use crate::{Layout, TensorError, View, ViewMut, layout::outside};
use std::ops::{Index, IndexMut};

/// Buffers start at a multiple of this many bytes, a cache line.
pub const ALIGNMENT: usize = 64;

// ANCHOR: tensor
/// A buffer and the layout of the elements in it.
pub struct Tensor<T> {
    buffer: Vec<T>,
    layout: Layout,
}
// ANCHOR_END: tensor

impl<T: Copy + Default> Tensor<T> {
    // ANCHOR: zeros
    /// A tensor filled with zeros. It starts on a cache line.
    pub fn zeros(shape: &[usize]) -> Result<Tensor<T>, TensorError> {
        let dense = Layout::contiguous(shape)?;
        let spare = ALIGNMENT / size_of::<T>().max(1);
        let len = dense.len() + spare;
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(len)
            .map_err(|_| TensorError::OutOfMemory)?;
        buffer.resize(len, T::default());
        let start = buffer.as_ptr().align_offset(ALIGNMENT);
        let start = if start <= spare { start } else { 0 };
        let layout =
            Layout::with_strides(shape, dense.strides(), start)?;
        Ok(Tensor { buffer, layout })
    }
    // ANCHOR_END: zeros

    /// A tensor with these elements, in the order of the index.
    pub fn from_slice(
        shape: &[usize],
        elements: &[T],
    ) -> Result<Tensor<T>, TensorError> {
        let mut new = Tensor::zeros(shape)?;
        let (expected, found) = (new.layout.len(), elements.len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        new.as_mut_slice().copy_from_slice(elements);
        Ok(new)
    }

    /// A tensor whose element number `n` is `f(n)`.
    pub fn from_fn(
        shape: &[usize],
        f: impl FnMut(usize) -> T,
    ) -> Result<Tensor<T>, TensorError> {
        let mut new = Tensor::zeros(shape)?;
        let numbers = (0..new.layout.len()).map(f);
        for (to, from) in new.as_mut_slice().iter_mut().zip(numbers) {
            *to = from;
        }
        Ok(new)
    }
}

impl<T> Tensor<T> {
    /// The sizes of the dimensions.
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    /// Where the elements are in the buffer.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    // ANCHOR: slices
    /// All elements in the order of the index.
    pub fn as_slice(&self) -> &[T] {
        let start = self.layout.offset();
        &self.buffer[start..start + self.layout.len()]
    }

    /// All elements in the order of the index, for writing.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        let start = self.layout.offset();
        &mut self.buffer[start..start + self.layout.len()]
    }

    /// A view of the whole tensor.
    pub fn view(&self) -> View<'_, T> {
        View::whole(&self.buffer, self.layout)
    }
    // ANCHOR_END: slices

    /// A view of the whole tensor, for writing.
    pub fn view_mut(&mut self) -> ViewMut<'_, T> {
        ViewMut::new(&mut self.buffer, self.layout)
            .expect("the layout of a tensor fits its buffer")
    }
}

impl<T: Copy + Default> Clone for Tensor<T> {
    /// The copy has its own place in memory, so another number of its
    /// elements comes before the first cache line.
    fn clone(&self) -> Self {
        Tensor::from_slice(self.shape(), self.as_slice())
            .expect("the shape was accepted before")
    }
}

impl<T, const N: usize> Index<[usize; N]> for Tensor<T> {
    type Output = T;

    fn index(&self, index: [usize; N]) -> &T {
        match self.layout.position(&index) {
            Some(p) => &self.buffer[p],
            None => outside(&index, &self.layout),
        }
    }
}

impl<T, const N: usize> IndexMut<[usize; N]> for Tensor<T> {
    fn index_mut(&mut self, index: [usize; N]) -> &mut T {
        match self.layout.position(&index) {
            Some(p) => &mut self.buffer[p],
            None => outside(&index, &self.layout),
        }
    }
}
