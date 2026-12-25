//! The kernel needs a register for each part of the tile, one for each
//! vector of `b`, and one for the element of `a`. A round loads the
//! vectors of `b` and one element of `a` per row.
//!
//! The common wrong answer counts only the tile. Then 7 x 2 and even
//! 8 x 2 seem to fit into 16 registers.

pub fn fits(rows: usize, vectors: usize, registers: usize) -> bool {
    rows * vectors + vectors < registers
}

pub fn cycles(rows: usize, vectors: usize, latency: usize) -> f64 {
    let units = (rows * vectors) as f64 / 2.0;
    let loads = (rows + vectors) as f64 / 2.0;
    units.max(loads).max(latency as f64)
}
