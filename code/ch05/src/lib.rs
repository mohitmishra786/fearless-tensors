//! The loops that chapter 5 measures, each one written in several ways.

// Clippy would replace the loops with an index. They are the subject here.
#![allow(clippy::needless_range_loop)]
// It would also replace `chunks_exact` with `as_chunks`. We compare them.
#![allow(clippy::chunks_exact_to_as_chunks)]

use tensor::{Layout, TensorError, View, ViewMut};

// ANCHOR: product
/// c += a * b for n x n matrices
#[inline(never)]
pub fn product_index(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..n {
        for j in 0..n {
            let mut sum = c[i * n + j];
            for p in 0..n {
                sum += a[i * n + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}
// ANCHOR_END: product

// ANCHOR: product_unchecked
#[inline(never)]
pub fn product_unchecked(
    n: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    let size = n.checked_mul(n).expect("n * n is too large");
    assert!(a.len() >= size && b.len() >= size && c.len() >= size);
    for i in 0..n {
        for j in 0..n {
            let mut sum = c[i * n + j];
            for p in 0..n {
                // SAFETY: i, j and p are at most n - 1. So both
                // positions are at most (n - 1) * n + n - 1, and that
                // is size - 1.
                sum += unsafe {
                    a.get_unchecked(i * n + p)
                        * b.get_unchecked(p * n + j)
                };
            }
            c[i * n + j] = sum;
        }
    }
}
// ANCHOR_END: product_unchecked

// ANCHOR: product_rows
#[inline(never)]
pub fn product_rows(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..n {
        let a_row = &a[i * n..][..n];
        for j in 0..n {
            let mut sum = c[i * n + j];
            for (a, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
                sum += a * b_row[j];
            }
            c[i * n + j] = sum;
        }
    }
}
// ANCHOR_END: product_rows

// ANCHOR: index
/// y += a * x for the first n elements
#[inline(never)]
pub fn axpy_index(n: usize, a: f32, x: &[f32], y: &mut [f32]) {
    for i in 0..n {
        y[i] += a * x[i];
    }
}
// ANCHOR_END: index

// ANCHOR: resliced
#[inline(never)]
pub fn axpy_resliced(n: usize, a: f32, x: &[f32], y: &mut [f32]) {
    let (x, y) = (&x[..n], &mut y[..n]);
    for i in 0..n {
        y[i] += a * x[i];
    }
}
// ANCHOR_END: resliced

// ANCHOR: zip
#[inline(never)]
pub fn axpy_zip(n: usize, a: f32, x: &[f32], y: &mut [f32]) {
    for (y, x) in y[..n].iter_mut().zip(&x[..n]) {
        *y += a * x;
    }
}
// ANCHOR_END: zip

// ANCHOR: exact
#[inline(never)]
pub fn axpy_exact(n: usize, a: f32, x: &[f32], y: &mut [f32]) {
    let xs = x[..n].chunks_exact(8);
    let mut ys = y[..n].chunks_exact_mut(8);
    let x_rest = xs.remainder();
    for (y, x) in ys.by_ref().zip(xs) {
        for i in 0..8 {
            y[i] += a * x[i];
        }
    }
    for (y, x) in ys.into_remainder().iter_mut().zip(x_rest) {
        *y += a * x;
    }
}
// ANCHOR_END: exact

// ANCHOR: chunks
#[inline(never)]
pub fn axpy_chunks(n: usize, a: f32, x: &[f32], y: &mut [f32]) {
    let (xs, x_rest) = x[..n].as_chunks::<8>();
    let (ys, y_rest) = y[..n].as_chunks_mut::<8>();
    for (y, x) in ys.iter_mut().zip(xs) {
        for i in 0..8 {
            y[i] += a * x[i];
        }
    }
    for (y, x) in y_rest.iter_mut().zip(x_rest) {
        *y += a * x;
    }
}
// ANCHOR_END: chunks

// ANCHOR: unchecked
#[inline(never)]
pub fn axpy_unchecked(n: usize, a: f32, x: &[f32], y: &mut [f32]) {
    assert!(n <= x.len() && n <= y.len());
    for i in 0..n {
        // SAFETY: i < n, and the line above compares n with both
        // lengths.
        unsafe { *y.get_unchecked_mut(i) += a * x.get_unchecked(i) };
    }
}
// ANCHOR_END: unchecked

// ANCHOR: owned
/// A vector inside of another type
pub struct Owned {
    pub data: Vec<f32>,
}

#[inline(never)]
pub fn axpy_owned(n: usize, a: f32, x: &Owned, y: &mut Owned) {
    for i in 0..n {
        y.data[i] += a * x.data[i];
    }
}
// ANCHOR_END: owned

// ANCHOR: views
#[inline(never)]
pub fn axpy_views(
    n: usize,
    a: f32,
    x: View<'_, f32>,
    mut y: ViewMut<'_, f32>,
) {
    for i in 0..n {
        y[[i]] += a * x[[i]];
    }
}

#[inline(never)]
pub fn axpy_rows(
    a: f32,
    x: View<'_, f32>,
    mut y: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let (x, y) = (x.row(&[])?, y.row_mut(&[])?);
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
    Ok(())
}
// ANCHOR_END: views

// ANCHOR: called
/// `Layout::position` as a call that the compiler cannot look into
#[inline(never)]
fn position(layout: &Layout, index: &[usize]) -> Option<usize> {
    layout.position(index)
}

#[inline(never)]
pub fn axpy_called(
    n: usize,
    a: f32,
    (x, x_layout): (&[f32], Layout),
    (y, y_layout): (&mut [f32], Layout),
) {
    for i in 0..n {
        let to = position(&y_layout, &[i]).unwrap();
        let from = position(&x_layout, &[i]).unwrap();
        y[to] += a * x[from];
    }
}
// ANCHOR_END: called

// ANCHOR: sum
/// The sum of the first n elements, one after the other
#[inline(never)]
pub fn sum_index(n: usize, x: &[f32]) -> f32 {
    let mut sum = 0.0;
    for i in 0..n {
        sum += x[i];
    }
    sum
}

#[inline(never)]
pub fn sum_unchecked(n: usize, x: &[f32]) -> f32 {
    assert!(n <= x.len());
    let mut sum = 0.0;
    for i in 0..n {
        // SAFETY: i < n, and the assertion compares n with the length.
        sum += unsafe { x.get_unchecked(i) };
    }
    sum
}
// ANCHOR_END: sum

// ANCHOR: gather
/// The sum of the elements that a list of indices names
#[inline(never)]
pub fn gather_index(x: &[u32], list: &[u32]) -> u32 {
    let mut sum = 0_u32;
    for &i in list {
        sum = sum.wrapping_add(x[i as usize]);
    }
    sum
}
// ANCHOR_END: gather

/// The same for floats
#[inline(never)]
pub fn gather_floats(x: &[f32], list: &[u32]) -> f32 {
    let mut sum = 0.0;
    for &i in list {
        sum += x[i as usize];
    }
    sum
}

// ANCHOR: indices
/// A list of indices, and a number that is larger than all of them
pub struct Indices<'a> {
    list: &'a [u32],
    limit: usize,
}

impl<'a> Indices<'a> {
    pub fn new(list: &'a [u32]) -> Self {
        let largest = list.iter().max();
        Indices { list, limit: largest.map_or(0, |&i| i as usize + 1) }
    }

    #[inline(never)]
    pub fn gather(&self, x: &[u32]) -> u32 {
        assert!(self.limit <= x.len());
        let mut sum = 0_u32;
        for &i in self.list {
            // SAFETY: i < limit by `new`, and nobody can change the
            // list while we borrow it. The assertion compares limit
            // with x.
            let element = unsafe { x.get_unchecked(i as usize) };
            sum = sum.wrapping_add(*element);
        }
        sum
    }
    // ANCHOR_END: indices

    /// The same for floats
    #[inline(never)]
    pub fn sum_floats(&self, x: &[f32]) -> f32 {
        assert!(self.limit <= x.len());
        let mut sum = 0.0;
        for &i in self.list {
            // SAFETY: as in `gather`.
            sum += unsafe { x.get_unchecked(i as usize) };
        }
        sum
    }
}

// ANCHOR: count
/// How often does each byte occur?
#[inline(never)]
pub fn count_slice(text: &[u8], counts: &mut [u32]) {
    for &byte in text {
        counts[byte as usize] += 1;
    }
}

#[inline(never)]
pub fn count_array(text: &[u8], counts: &mut [u32; 256]) {
    for &byte in text {
        counts[byte as usize] += 1;
    }
}
// ANCHOR_END: count

// ANCHOR: smooth
/// Each element becomes the sum of itself and its two neighbours.
#[inline(never)]
pub fn smooth_index(x: &[f32], y: &mut [f32]) {
    for i in 1..x.len() - 1 {
        y[i] = x[i - 1] + x[i] + x[i + 1];
    }
}

#[inline(never)]
pub fn smooth_windows(x: &[f32], y: &mut [f32]) {
    for (y, x) in y[1..].iter_mut().zip(x.array_windows::<3>()) {
        *y = x[0] + x[1] + x[2];
    }
}
// ANCHOR_END: smooth

// ANCHOR: rows
/// Add a multiple of row p of b to row i of c. Both have n columns.
#[inline(never)]
pub fn row_index(
    n: usize,
    (i, p): (usize, usize),
    a: f32,
    b: &[f32],
    c: &mut [f32],
) {
    for j in 0..n {
        c[i * n + j] += a * b[p * n + j];
    }
}

#[inline(never)]
pub fn row_slices(
    n: usize,
    (i, p): (usize, usize),
    a: f32,
    b: &[f32],
    c: &mut [f32],
) {
    let (b, c) = (&b[p * n..][..n], &mut c[i * n..][..n]);
    for (c, b) in c.iter_mut().zip(b) {
        *c += a * b;
    }
}
// ANCHOR_END: rows
