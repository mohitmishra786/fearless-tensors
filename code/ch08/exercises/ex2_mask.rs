//! Exercise 2. A mask for the last elements.
//!
//! `_mm256_maskload_ps` loads 8 floats, but only those whose mask has its
//! highest bit set. The others become zero, and their memory is not read.
//! Write the mask for the first `n` of 8 elements.
//!
//! Fails with: the highest bit decides

pub fn mask(n: usize) -> [i32; 8] {
    std::array::from_fn(|i| if i < n { 1 } else { 0 })
}
