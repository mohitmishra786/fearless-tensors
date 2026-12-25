//! Exercise 4. Strides from Python.
//!
//! Arrays in Python have strides, as ours do, but they count bytes. An
//! array of `f32` with the shape [2, 3] has the strides (12, 4). We
//! want to look at it without a copy, so the strides have to become
//! numbers of elements.
//!
//! This is not always possible. A column of a table can have 6 bytes
//! from one number to the next. Return `None` then. Strides may be
//! negative or 0. `size` is the size of an element.
//!
//! Fails with: no whole number of elements

/// Strides in elements, if there are any
pub fn in_elements(
    strides: &[isize],
    size: usize,
) -> Option<Vec<isize>> {
    let size = size as isize;
    Some(strides.iter().map(|stride| stride / size).collect())
}
