//! Exercise 1. What a tile needs.
//!
//! A tile has `rows` rows with `vectors` registers each. `fits` says if
//! the kernel can keep everything in registers. `cycles` is the least
//! number of cycles for one round of the kernel: one multiply-add for
//! each register of the tile, on a processor with 2 units and 2 loads per
//! cycle. A round cannot be shorter than the latency.
//!
//! Fails with: 7 x 2 needs 17 registers

pub fn fits(rows: usize, vectors: usize, registers: usize) -> bool {
    rows * vectors <= registers
}

pub fn cycles(rows: usize, vectors: usize, latency: usize) -> f64 {
    let units = (rows * vectors) as f64 / 2.0;
    units.max(latency as f64)
}
