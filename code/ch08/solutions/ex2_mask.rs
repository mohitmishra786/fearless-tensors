//! Exercise 2. A mask for the last elements.
//!
//! `_mm256_maskload_ps` loads 8 floats, but only those whose mask has its
//! highest bit set. The others become zero, and their memory is not read.
//! Write the mask for the first `n` of 8 elements.
//!
//! The highest bit of an `i32` is its sign. So -1 loads an element, and 0
//! does not. The starter uses 1, as in many other places a mask is 0 or 1.
//! The highest bit of 1 is not set, and nothing is loaded.
//!
//! `-i32::from(i < n)` writes the same without a branch.

pub fn mask(n: usize) -> [i32; 8] {
    std::array::from_fn(|i| if i < n { -1 } else { 0 })
}
