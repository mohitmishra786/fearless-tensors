//! Exercise 4. A rest that is loaded together with its neighbours.
//!
//! For the last elements, this sum takes the last 8 of the whole slice.
//! There are always 8, so no loop over single elements is needed.
//!
//! Fails with: some elements count twice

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
    if !rest.is_empty() {
        for i in 0..8 {
            sums[i] += last[i];
        }
    }
    sums.iter().sum()
}
