//! Views that write: a pointer, a layout and an exclusive borrow.
#![allow(unsafe_code)]

use crate::{Layout, TensorError, View, layout::outside};
use std::marker::PhantomData;
use std::ops::{Index, IndexMut, Range};
use std::ptr::NonNull;
use std::slice;

// ANCHOR: view_mut
/// Elements that belong to somebody else, for reading and writing.
///
/// Three promises hold for every value of this type:
///
/// 1. For each position `p` of the layout, `data + p` is an element of
///    one buffer that was borrowed for `'a`.
/// 2. Different indices lead to different positions.
/// 3. During `'a`, nobody else uses the elements at these positions.
pub struct ViewMut<'a, T> {
    data: NonNull<T>,
    layout: Layout,
    borrow: PhantomData<&'a mut [T]>,
}
// ANCHOR_END: view_mut

// ANCHOR: send
// SAFETY: by promise 3 a view is the only way to its elements, like a
// `&'a mut [T]`, which is `Send` when `T` is.
unsafe impl<T: Send> Send for ViewMut<'_, T> {}

// SAFETY: a shared `ViewMut` only gives out `&T`. So it is like a
// `&&mut [T]`, which may go to other threads when `T` is `Sync`.
unsafe impl<T: Sync> Sync for ViewMut<'_, T> {}
// ANCHOR_END: send

impl<'a, T> ViewMut<'a, T> {
    // ANCHOR: new
    /// Write to `data` through a layout. Every position has to be
    /// inside, and no two indices may share one.
    pub fn new(
        data: &'a mut [T],
        layout: Layout,
    ) -> Result<ViewMut<'a, T>, TensorError> {
        if layout.needs() > data.len() {
            return Err(TensorError::OutOfRange);
        }
        if !layout.is_injective() {
            return Err(TensorError::Overlap);
        }
        let data = NonNull::from(data).cast();
        Ok(ViewMut { data, layout, borrow: PhantomData })
    }
    // ANCHOR_END: new

    /// The sizes of the dimensions.
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    /// Where the elements are in the buffer.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    // ANCHOR: get
    /// The element at an index, if it is inside of the shape.
    pub fn get(&self, index: &[usize]) -> Option<&T> {
        let p = self.layout.position(index)?;
        // SAFETY: promise 1 makes the pointer valid. The result borrows
        // `self`, so nobody can write through this view meanwhile, and
        // by promise 3 nobody else can.
        Some(unsafe { self.data.add(p).as_ref() })
    }

    /// The element at an index, for writing.
    pub fn get_mut(&mut self, index: &[usize]) -> Option<&mut T> {
        let p = self.layout.position(index)?;
        // SAFETY: as in `get`, and the result borrows `self` for itself
        // alone, so this is the only reference to the element.
        Some(unsafe { self.data.add(p).as_mut() })
    }
    // ANCHOR_END: get

    // ANCHOR: split_at
    /// Two views: the indices of dimension `d` before `at`, and the
    /// rest.
    pub fn split_at(
        self,
        d: usize,
        at: usize,
    ) -> Result<(ViewMut<'a, T>, ViewMut<'a, T>), TensorError> {
        let size =
            *self.shape().get(d).ok_or(TensorError::OutOfRange)?;
        let rest =
            size.checked_sub(at).ok_or(TensorError::OutOfRange)?;
        let left = self.layout.stepped(d, 0, at, 1)?;
        let right = self.layout.stepped(d, at, rest, 1)?;
        // The two layouts have no index of `self` in common. By promise
        // 2 they have no position in common either. `self` is gone, so
        // each half is the only way to its elements.
        Ok((self.with(left), self.with(right)))
    }
    // ANCHOR_END: split_at

    /// The same buffer with another layout. The caller makes sure that
    /// the three promises hold for the result.
    fn with(&self, layout: Layout) -> ViewMut<'a, T> {
        ViewMut { data: self.data, layout, borrow: PhantomData }
    }

    // ANCHOR: parts
    /// Cut the view into parts of `size` along a dimension, one after
    /// the other. The last one can be smaller.
    pub fn parts(
        self,
        d: usize,
        size: usize,
    ) -> impl Iterator<Item = ViewMut<'a, T>> {
        let mut rest = Some(self);
        std::iter::from_fn(move || {
            let view = rest.take()?;
            let left = *view.shape().get(d)?;
            if left == 0 {
                return None;
            }
            let at = size.clamp(1, left);
            let (part, others) = view.split_at(d, at).ok()?;
            rest = Some(others);
            Some(part)
        })
    }
    // ANCHOR_END: parts

    // ANCHOR: reborrow
    /// A second view of the same elements. This one can be used again
    /// when the second is gone.
    pub fn reborrow(&mut self) -> ViewMut<'_, T> {
        self.with(self.layout)
    }
    // ANCHOR_END: reborrow

    /// Dimensions `a` and `b` change places.
    pub fn transpose(
        self,
        a: usize,
        b: usize,
    ) -> Result<ViewMut<'a, T>, TensorError> {
        Ok(self.with(self.layout.transposed(a, b)?))
    }

    /// The part of dimension `d` in a range.
    pub fn slice(
        self,
        d: usize,
        range: Range<usize>,
    ) -> Result<ViewMut<'a, T>, TensorError> {
        let count = range
            .end
            .checked_sub(range.start)
            .ok_or(TensorError::OutOfRange)?;
        self.step(d, range.start, count, 1)
    }

    /// `count` elements of dimension `d`, from `start`, each `step`
    /// further than the last.
    pub fn step(
        self,
        d: usize,
        start: usize,
        count: usize,
        step: isize,
    ) -> Result<ViewMut<'a, T>, TensorError> {
        Ok(self.with(self.layout.stepped(d, start, count, step)?))
    }

    /// The same elements in the same order under another shape.
    pub fn reshape(
        self,
        shape: &[usize],
    ) -> Result<ViewMut<'a, T>, TensorError> {
        Ok(self.with(self.layout.reshaped(shape)?))
    }

    // ANCHOR: row_mut
    /// One row as a slice, if its elements are neighbours. The index
    /// names all dimensions except for the last.
    pub fn row_mut(
        &mut self,
        index: &[usize],
    ) -> Result<&mut [T], TensorError> {
        let row = self.layout.row(index)?;
        // SAFETY: every position in the range belongs to an element of
        // this view, so promises 1 and 3 hold for the whole slice.
        Ok(unsafe {
            let first = self.data.add(row.start);
            slice::from_raw_parts_mut(first.as_ptr(), row.len())
        })
    }
    // ANCHOR_END: row_mut

    // ANCHOR: view
    /// The same elements for reading. The elements must not have gaps
    /// between them, because the gaps can belong to somebody else.
    pub fn view(&self) -> Result<View<'_, T>, TensorError> {
        let range = self
            .layout
            .dense_range()
            .ok_or(TensorError::NotContiguous)?;
        // SAFETY: every position in the range belongs to an element of
        // this view. The slice borrows `self`, so nobody writes to it.
        let data = unsafe {
            let first = self.data.add(range.start);
            slice::from_raw_parts(first.as_ptr(), range.len())
        };
        View::new(data, self.layout.moved_back(range.start))
    }
    // ANCHOR_END: view

    /// All elements in the order of the index, for writing.
    pub fn iter_mut(&mut self) -> IterMut<'_, T> {
        self.reborrow().into_iter()
    }
}

// ANCHOR: iter
/// Every element of a `ViewMut` once, in the order of the index.
pub struct IterMut<'a, T> {
    view: ViewMut<'a, T>,
    next: usize,
}

impl<'a, T> Iterator for IterMut<'a, T> {
    type Item = &'a mut T;

    fn next(&mut self) -> Option<&'a mut T> {
        if self.next == self.view.layout.len() {
            return None;
        }
        let p = self.view.layout.nth(self.next);
        self.next += 1;
        // SAFETY: promise 1 makes the pointer valid for 'a. Each call
        // has another index, so by promise 2 each reference that this
        // iterator gives out leads to another element.
        Some(unsafe { self.view.data.add(p).as_mut() })
    }
}
// ANCHOR_END: iter

impl<'a, T> IntoIterator for ViewMut<'a, T> {
    type Item = &'a mut T;
    type IntoIter = IterMut<'a, T>;

    fn into_iter(self) -> IterMut<'a, T> {
        IterMut { view: self, next: 0 }
    }
}

impl<T, const N: usize> Index<[usize; N]> for ViewMut<'_, T> {
    type Output = T;

    fn index(&self, index: [usize; N]) -> &T {
        match self.get(&index) {
            Some(element) => element,
            None => outside(&index, &self.layout),
        }
    }
}

// ANCHOR: index_mut
impl<T, const N: usize> IndexMut<[usize; N]> for ViewMut<'_, T> {
    fn index_mut(&mut self, index: [usize; N]) -> &mut T {
        if self.layout.position(&index).is_none() {
            outside(&index, &self.layout);
        }
        self.get_mut(&index).expect("it was inside before")
    }
}
// ANCHOR_END: index_mut
