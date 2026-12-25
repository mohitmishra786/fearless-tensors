//! Exercise 4. A rest that is loaded together with its neighbours.
//!
//! For the last elements, this sum takes the last 8 of the whole slice.
//! There are always 8, so no loop over single elements is needed.
//!
//! The last 8 elements overlap with the chunk before them, and the loop has
//! counted those already. For a maximum this trick is right, because an
//! element may be compared twice. For a sum the overlap has to be zero.
//!
//! With 8 - rest.len() elements too many at the front, the solution skips
//! them. In a kernel with intrinsics, a mask does the same.

#![allow(clippy::needless_range_loop)]

pub fn sum(x: &[f32]) -> f32 {
    let (chunks, rest) = x.as_chunks::<8>();
    let Some(last) = x.last_chunk::<8>() else {
        return rest.iter().sum();
    };
    let mut sums = [0.0; 8];
    for x in chunks {
        for i in 0..8 {
            sums[i] += x[i];
        }
    }
    let known = 8 - rest.len();
    for i in 0..8 {
        sums[i] += if i < known { 0.0 } else { last[i] };
    }
    sums.iter().sum()
}
