//! Shapes, strides and offsets: integers only.
#![forbid(unsafe_code)]

use crate::TensorError;
use std::fmt;
use std::ops::Range;

/// The largest number of dimensions.
pub const MAX_DIMS: usize = 4;

// ANCHOR: layout
/// Where the elements of a tensor are in its buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    dims: usize,
    shape: [usize; MAX_DIMS],
    stride: [isize; MAX_DIMS],
    offset: usize,
}
// ANCHOR_END: layout

// Two promises hold for every layout. The functions below rely on them.
//
// 1. The product of all sizes, with 1 in place of each 0, is at most
//    isize::MAX. So every size and every number of elements fits.
// 2. If there are elements, then the position of each one is between 0
//    and isize::MAX. So the sums in `position` do not overflow.

// ANCHOR: element_count
/// The number of elements of a shape, or `None` if it does not fit.
pub fn element_count(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1, |n: usize, &size| n.checked_mul(size))
}
// ANCHOR_END: element_count

impl Layout {
    // ANCHOR: contiguous
    /// Row after row, without gaps, from position 0.
    pub fn contiguous(shape: &[usize]) -> Result<Layout, TensorError> {
        let dims = shape.len();
        if dims > MAX_DIMS {
            return Err(TensorError::Dimensions(dims));
        }
        let mut new = Layout {
            dims,
            shape: [0; MAX_DIMS],
            stride: [0; MAX_DIMS],
            offset: 0,
        };
        let mut step: isize = 1;
        for d in (0..dims).rev() {
            new.shape[d] = shape[d];
            new.stride[d] = step;
            let size = isize::try_from(shape[d].max(1)).ok();
            step = size
                .and_then(|size| step.checked_mul(size))
                .ok_or(TensorError::TooLarge)?;
        }
        Ok(new)
    }
    // ANCHOR_END: contiguous

    // ANCHOR: with_strides
    /// Any strides, as long as every position fits.
    pub fn with_strides(
        shape: &[usize],
        stride: &[isize],
        offset: usize,
    ) -> Result<Layout, TensorError> {
        let mut new = Layout::contiguous(shape)?;
        if stride.len() != shape.len() {
            return Err(TensorError::Dimensions(stride.len()));
        }
        new.stride[..new.dims].copy_from_slice(stride);
        new.offset = offset;
        new.ends().ok_or(TensorError::OutOfRange)?;
        Ok(new)
    }
    // ANCHOR_END: with_strides

    /// The sizes of the dimensions.
    pub fn shape(&self) -> &[usize] {
        &self.shape[..self.dims]
    }

    /// The step to the next element, for each dimension.
    pub fn strides(&self) -> &[isize] {
        &self.stride[..self.dims]
    }

    /// The position of the first element.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.shape().iter().product()
    }

    /// Is there no element at all?
    pub fn is_empty(&self) -> bool {
        self.shape().contains(&0)
    }

    #[inline]
    // ANCHOR: position
    /// The position of an element in the buffer, or `None` if the index
    /// is outside of the shape.
    pub fn position(&self, index: &[usize]) -> Option<usize> {
        if index.len() != self.dims {
            return None;
        }
        let mut position = self.offset as isize;
        for (d, &i) in index.iter().enumerate() {
            if i >= self.shape[d] {
                return None;
            }
            position += i as isize * self.stride[d];
        }
        Some(position as usize)
    }
    // ANCHOR_END: position

    // ANCHOR: ends
    /// The lowest and the highest position, or `None` if one of them
    /// does not fit. A layout without elements uses no position.
    fn ends(&self) -> Option<(isize, isize)> {
        let offset = isize::try_from(self.offset).ok()?;
        let (mut low, mut high) = (offset, offset);
        if self.is_empty() {
            return Some((low, high));
        }
        for d in 0..self.dims {
            let last = self.shape[d] as isize - 1;
            let way = last.checked_mul(self.stride[d])?;
            let end = if way < 0 { &mut low } else { &mut high };
            *end = end.checked_add(way)?;
        }
        (low >= 0).then_some((low, high))
    }
    // ANCHOR_END: ends

    /// The number of elements a buffer needs for this layout.
    pub fn needs(&self) -> usize {
        match self.ends() {
            Some((_, high)) if !self.is_empty() => high as usize + 1,
            _ => 0,
        }
    }

    // ANCHOR: transposed
    /// Dimensions `a` and `b` change places.
    pub fn transposed(
        &self,
        a: usize,
        b: usize,
    ) -> Result<Layout, TensorError> {
        if a >= self.dims || b >= self.dims {
            return Err(TensorError::OutOfRange);
        }
        let mut new = *self;
        new.shape.swap(a, b);
        new.stride.swap(a, b);
        Ok(new)
    }
    // ANCHOR_END: transposed

    // ANCHOR: stepped_stride
    /// `count` elements of dimension `d`, from `start`, each `step`
    /// further than the last. A negative step goes backwards. A step
    /// of 0 would repeat an element, and is refused.
    pub fn stepped(
        &self,
        d: usize,
        start: usize,
        count: usize,
        step: isize,
    ) -> Result<Layout, TensorError> {
        let size =
            *self.shape().get(d).ok_or(TensorError::OutOfRange)?;
        let mut new = *self;
        new.shape[d] = count;
        new.stride[d] = self.stride[d]
            .checked_mul(step)
            .ok_or(TensorError::TooLarge)?;
        if count == 0 {
            return Ok(new); // no element, so no position to check
        }
        // ANCHOR_END: stepped_stride
        // ANCHOR: stepped_offset
        let last = isize::try_from(count - 1)
            .ok()
            .and_then(|n| n.checked_mul(step))
            .and_then(|way| start.checked_add_signed(way));
        let outside = last.is_none_or(|last| last >= size);
        if step == 0 || start >= size || outside {
            return Err(TensorError::OutOfRange);
        }
        if !self.is_empty() {
            let way = start as isize * self.stride[d];
            new.offset = (self.offset as isize + way) as usize;
        }
        Ok(new)
    }
    // ANCHOR_END: stepped_offset

    // ANCHOR: broadcast
    /// The same elements under a larger shape. A size of 1, and a
    /// dimension that is missing at the front, repeat what they have.
    /// Their stride is 0.
    pub fn broadcast(
        &self,
        shape: &[usize],
    ) -> Result<Layout, TensorError> {
        let mut new = Layout::contiguous(shape)?;
        new.offset = self.offset;
        let missing = new.dims.checked_sub(self.dims);
        let missing =
            missing.ok_or(TensorError::Dimensions(self.dims))?;
        new.stride[..missing].fill(0);
        for d in 0..self.dims {
            let (found, expected) = (self.shape[d], shape[missing + d]);
            new.stride[missing + d] = match found {
                _ if found == expected => self.stride[d],
                1 => 0,
                _ => {
                    return Err(TensorError::Count { expected, found });
                }
            };
        }
        Ok(new)
    }
    // ANCHOR_END: broadcast

    // ANCHOR: runs
    /// Group the dimensions into runs that one step can walk through.
    /// The last run comes first. Returns their number.
    fn runs(&self) -> ([Run; MAX_DIMS], usize) {
        let mut runs = [Run { weight: 1, len: 1, step: 0 }; MAX_DIMS];
        let (mut count, mut weight) = (0, 1);
        for d in (0..self.dims).rev() {
            let (size, stride) = (self.shape[d], self.stride[d]);
            if size == 1 {
                continue; // its index is always 0
            }
            let last = &mut runs[count.max(1) - 1];
            let through = last.step.checked_mul(last.len as isize);
            if count > 0 && through == Some(stride) {
                last.len *= size;
            } else {
                runs[count] = Run { weight, len: size, step: stride };
                count += 1;
            }
            weight *= size;
        }
        (runs, count)
    }
    // ANCHOR_END: runs

    // ANCHOR: reshaped
    /// The same elements in the same order under another shape.
    pub fn reshaped(
        &self,
        shape: &[usize],
    ) -> Result<Layout, TensorError> {
        let mut new = Layout::contiguous(shape)?;
        new.offset = self.offset;
        let (expected, found) = (self.len(), new.len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        if self.is_empty() {
            return Ok(new);
        }
        let (runs, count) = self.runs();
        for d in 0..new.dims {
            let (size, weight) = (new.shape[d], new.stride[d] as usize);
            if size == 1 {
                continue;
            }
            let run = runs[..count]
                .iter()
                .find(|r| r.holds(weight, size))
                .ok_or(TensorError::NeedsCopy)?;
            new.stride[d] = run.step * (weight / run.weight) as isize;
        }
        Ok(new)
    }
    // ANCHOR_END: reshaped

    /// Are the elements next to each other, in the order of the index?
    pub fn is_contiguous(&self) -> bool {
        if self.is_empty() {
            return true;
        }
        let (runs, count) = self.runs();
        count == 0 || (count == 1 && runs[0].step == 1)
    }

    // ANCHOR: injective
    /// Do different indices always lead to different positions? The
    /// answer `false` can be too careful, and `true` is always right.
    pub fn is_injective(&self) -> bool {
        if self.is_empty() {
            return true;
        }
        let mut steps = [(0, 0); MAX_DIMS];
        for d in 0..self.dims {
            let stride = self.stride[d].unsigned_abs();
            steps[d] = (stride, self.shape[d] - 1);
        }
        steps.sort_unstable();
        let mut reach = 0; // of all smaller strides together
        for (stride, last) in steps {
            if last > 0 && stride <= reach {
                return false;
            }
            reach += stride * last;
        }
        true
    }
    // ANCHOR_END: injective

    /// Are the elements of each row neighbours? A row is a step through
    /// the last dimension.
    pub fn has_rows(&self) -> bool {
        match (self.shape().last(), self.strides().last()) {
            (Some(&size), Some(&stride)) => size <= 1 || stride == 1,
            _ => false,
        }
    }

    /// The positions of one row, if its elements are neighbours. The
    /// index names all dimensions except for the last.
    pub fn row(
        &self,
        index: &[usize],
    ) -> Result<Range<usize>, TensorError> {
        if index.len() + 1 != self.dims {
            return Err(TensorError::Dimensions(index.len() + 1));
        }
        let (len, stride) = (self.shape[index.len()], self.strides());
        if index.iter().zip(self.shape()).any(|(i, size)| i >= size) {
            return Err(TensorError::OutOfRange);
        }
        if len > 1 && stride[index.len()] != 1 {
            return Err(TensorError::NotContiguous);
        }
        if len == 0 {
            return Ok(0..0);
        }
        let steps = index.iter().zip(stride);
        let way: isize = steps.map(|(&i, &s)| i as isize * s).sum();
        let start = (self.offset as isize + way) as usize;
        Ok(start..start + len)
    }

    /// The positions from the lowest to the highest, if every one of
    /// them belongs to an element.
    pub(crate) fn dense_range(&self) -> Option<Range<usize>> {
        if self.is_empty() {
            return Some(0..0);
        }
        let (low, high) = self.ends()?;
        let range = low as usize..high as usize + 1;
        let dense = self.is_injective() && range.len() == self.len();
        dense.then_some(range)
    }

    /// The same layout for a buffer that starts `by` positions later.
    pub(crate) fn moved_back(mut self, by: usize) -> Layout {
        if !self.is_empty() {
            self.offset -= by;
        }
        self
    }

    /// The position of element `n` in the order of the index. `n` has
    /// to be less than `len()`.
    pub(crate) fn nth(&self, mut n: usize) -> usize {
        let mut position = self.offset as isize;
        for d in (0..self.dims).rev() {
            let i = n % self.shape[d];
            n /= self.shape[d];
            position += i as isize * self.stride[d];
        }
        position as usize
    }
}

// ANCHOR: run
/// Neighbouring dimensions that one step walks through.
#[derive(Clone, Copy)]
struct Run {
    /// How many elements later in the order one step leads
    weight: usize,
    /// The number of steps, from one end to the other
    len: usize,
    /// How far one step goes in the buffer
    step: isize,
}

impl Run {
    /// Can this run be cut so that one piece has `size` steps, and each
    /// of them leads `weight` elements on in the order?
    fn holds(&self, weight: usize, size: usize) -> bool {
        weight.is_multiple_of(self.weight)
            && weight * size <= self.weight * self.len
    }
}
// ANCHOR_END: run

impl fmt::Debug for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "shape {:?} strides {:?} offset {}",
            self.shape(),
            self.strides(),
            self.offset
        )
    }
}

// ANCHOR: outside
/// The panic of `[[i, j]]`, apart from the code that checks the index.
#[cold]
#[inline(never)]
#[track_caller]
pub(crate) fn outside(index: &[usize], layout: &Layout) -> ! {
    panic!("{index:?} is not in {layout:?}")
}
// ANCHOR_END: outside
