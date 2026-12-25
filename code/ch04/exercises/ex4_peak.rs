//! Exercise 4. How many floating point operations per cycle can a loop
//! of multiply-adds reach?
//!
//! Fails with: too many for so few chains

/// `units` can start one instruction each per cycle, and a result is
/// ready after `latency` cycles. An instruction works on `lanes` floats.
/// The loop has `chains` sums that do not depend on each other.
pub fn flops_per_cycle(
    units: u32,
    latency: u32,
    lanes: u32,
    chains: u32,
) -> f64 {
    let _ = (latency, chains);
    f64::from(2 * units * lanes)
}
