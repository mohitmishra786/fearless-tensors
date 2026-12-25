//! Exercise 4. What does a check cost in cycles? The answer explains why
//! `sum_unchecked` is not faster than `sum_index`.
//!
//! A loop has two limits, and the larger one is its time: the chain, and
//! the number of instructions divided by the width. A check adds
//! instructions, so it moves only the second limit. As long as that one
//! is smaller than the chain, the check fills places that would have
//! stayed empty.
//!
//! The starter counts the check as if every place was taken already. That
//! is right for a loop without a chain, and it is the reason why checks
//! have a worse reputation than they deserve.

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
    let time = |instructions: f64| chain.max(instructions / width);
    time(work + check) - time(work)
}
