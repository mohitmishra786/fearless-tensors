//! Exercise 4. How many floating point operations per cycle can a loop
//! of multiply-adds reach?
//!
//! There are two limits, and the smaller one counts. The units can start
//! `units` instructions per cycle. And each chain can start one every
//! `latency` cycles, because it has to wait for its own last result, so
//! all of them together start `chains / latency`. A multiply-add does 2
//! operations on each of its lanes.
//!
//! The starter is right when chains >= units * latency. With one chain,
//! two units and a latency of 4 it is wrong by a factor of 8.

/// `units` can start one instruction each per cycle, and a result is
/// ready after `latency` cycles. An instruction works on `lanes` floats.
/// The loop has `chains` sums that do not depend on each other.
pub fn flops_per_cycle(
    units: u32,
    latency: u32,
    lanes: u32,
    chains: u32,
) -> f64 {
    let started =
        f64::from(units).min(f64::from(chains) / f64::from(latency));
    started * f64::from(2 * lanes)
}
