//! Exercise 3. How many sums does a dot product need?
//!
//! The processor starts `per_cycle` fused multiply-adds in each cycle, and
//! each one has its result after `latency` cycles. A register has `lanes`
//! floats.
//!
//! There are two limits, and the slower one counts. Each sum gets one
//! addition per `latency` cycles, so all together get `sums / latency` per
//! cycle. The units can do `per_cycle`. The smaller of both is the number
//! of operations per cycle, and each has `lanes` elements.
//!
//! The limits meet at `latency * per_cycle` sums. For a latency of 4 and
//! two units these are 8. The common wrong answer is 4: it forgets that
//! the second unit also needs something to do while the first one waits.

/// The cycles per element with `sums` registers for sums.
pub fn cycles(
    latency: u32,
    per_cycle: u32,
    lanes: u32,
    sums: u32,
) -> f64 {
    let by_latency = f64::from(sums) / f64::from(latency);
    let operations = by_latency.min(f64::from(per_cycle));
    1.0 / (operations * f64::from(lanes))
}

/// The smallest number of sums that reaches the best speed.
pub fn enough(latency: u32, per_cycle: u32) -> u32 {
    latency * per_cycle
}
