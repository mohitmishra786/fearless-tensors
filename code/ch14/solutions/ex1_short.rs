//! Exercise 1, solved. The bytes have to be a multiple of 2^32, and
//! then only 0 is left of them. 4 is 2^2, so dim * words has to be a
//! multiple of 2^30. Two times 2^15 is enough.
//!
//! The program would go on with a matrix of 4 GiB that is not there.
//! The library uses `checked_mul`, which has a result for this case:
//! `None`.

/// If the file has 4 bytes for each number of its first matrix
pub fn accepts(dim: u32, words: u32, length: usize) -> bool {
    let bytes = dim.wrapping_mul(words).wrapping_mul(4);
    bytes.wrapping_add(28) as usize == length
}

/// `dim` and `words`, both between 1 and 1,000,000
pub fn craft() -> (u32, u32) {
    (1 << 15, 1 << 15)
}
