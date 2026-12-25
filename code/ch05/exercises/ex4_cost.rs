//! Exercise 4. What does a check cost in cycles? The answer explains why
//! `sum_unchecked` is not faster than `sum_index`.
//!
//! Fails with: the chain hides the check

/// The additional cycles for each element of a loop.
///
/// One element takes `work` instructions, and its checks take `check`
/// more. The processor starts up to `width` instructions per cycle. If
/// each element needs the result of the last one, that result takes
/// `chain` cycles. A loop without such a chain has `chain` = 0.
pub fn cost_of_check(
    chain: f64,
    work: f64,
    check: f64,
    width: f64,
) -> f64 {
    let _ = (chain, work);
    check / width
}
