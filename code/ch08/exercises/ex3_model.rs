//! Exercise 3. How many sums does a dot product need?
//!
//! The processor starts `per_cycle` fused multiply-adds in each cycle, and
//! each one has its result after `latency` cycles. A register has `lanes`
//! floats.
//!
//! Fails with: more sums do not help for ever

/// The cycles per element with `sums` registers for sums.
pub fn cycles(
    latency: u32,
    per_cycle: u32,
    lanes: u32,
    sums: u32,
) -> f64 {
    let _ = per_cycle;
    f64::from(latency) / f64::from(lanes * sums)
}

/// The smallest number of sums that reaches the best speed.
pub fn enough(latency: u32, per_cycle: u32) -> u32 {
    let _ = per_cycle;
    latency
}
