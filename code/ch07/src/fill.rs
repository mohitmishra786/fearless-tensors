//! Four ways to get a packed copy of a matrix with rows of `row` floats,
//! in panels of 8 columns.
#![allow(unsafe_code)]

use std::mem::MaybeUninit;

pub const NR: usize = 8;

/// The rows of all panels, in the order in which a packed copy has them
fn pieces(x: &[f32], row: usize) -> impl Iterator<Item = &[f32; NR]> {
    assert!(row.is_multiple_of(NR) && x.len().is_multiple_of(row));
    (0..row / NR).flat_map(move |panel| {
        x.chunks_exact(row).map(move |x| &x.as_chunks().0[panel])
    })
}

// ANCHOR: zeros
/// Fill the memory with zeros, then write the elements over them.
#[inline(never)]
pub fn zeros(x: &[f32], row: usize) -> Vec<f32> {
    let mut to = Vec::with_capacity(x.len());
    to.resize(x.len(), 0.0);
    copy(x, row, &mut to);
    to
}
// ANCHOR_END: zeros

/// Write over a buffer that has the right length.
#[inline(never)]
pub fn copy(x: &[f32], row: usize, to: &mut [f32]) {
    let to = to.as_chunks_mut::<NR>().0.iter_mut();
    pieces(x, row).zip(to).for_each(|(x, to)| *to = *x);
}

// ANCHOR: extended
/// Append the elements. The vector never contains anything else.
#[inline(never)]
pub fn extended(x: &[f32], row: usize) -> Vec<f32> {
    let mut to = Vec::with_capacity(x.len());
    pieces(x, row).for_each(|x| to.extend_from_slice(x));
    to
}
// ANCHOR_END: extended

// ANCHOR: uninit
/// Write into memory that has no value yet, then say that it has one.
#[inline(never)]
pub fn uninit(x: &[f32], row: usize) -> Vec<f32> {
    let mut to: Vec<f32> = Vec::with_capacity(x.len());
    let spare: &mut [MaybeUninit<f32>] = to.spare_capacity_mut();
    let (spare, _) = spare.as_chunks_mut::<NR>();
    let mut written = 0;
    pieces(x, row).zip(spare).for_each(|(x, to)| {
        *to = x.map(MaybeUninit::new);
        written += NR;
    });
    // SAFETY: the loop wrote the first `written` elements. There are
    // not more of them than the capacity, because `spare` ends there.
    unsafe { to.set_len(written) };
    to
}
// ANCHOR_END: uninit
