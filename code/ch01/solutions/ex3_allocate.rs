//! Exercise 3. The number of bytes for a batch of matrices, each with
//! rows rounded up to full cache lines of 64 bytes.
//!
//! Every multiplication and the addition of the rounding can leave the
//! range of a usize, so each one is checked. The check at the end of the
//! starter came too late: a product that wrapped around can have any
//! size, and it is often larger than a row. It also refused a batch of
//! zero matrices, which needs zero bytes.
//!
//! `next_multiple_of` has the same problem in its plain form. The
//! checked one returns `None`.

pub fn padded_bytes(
    batch: usize,
    rows: usize,
    columns: usize,
) -> Option<usize> {
    let row = columns.checked_mul(4)?.checked_next_multiple_of(64)?;
    batch.checked_mul(rows)?.checked_mul(row)
}
