//! Exercise 3. The number of bytes for a batch of matrices, each with
//! rows rounded up to full cache lines of 64 bytes.
//!
//! The author ran the tests in a debug build, where an overflow stops
//! the program. In a release build it does not.
//!
//! Fails with: overflow

pub fn padded_bytes(
    batch: usize,
    rows: usize,
    columns: usize,
) -> Option<usize> {
    let row = (columns * 4 + 63) / 64 * 64;
    let bytes = batch * rows * row;
    if bytes < row { None } else { Some(bytes) }
}
