//! Exercise 2. Where another library wins.
//!
//! Our product copies b before it calculates. For a matrix a with few
//! rows this is a waste, and a library that has a second way wins there.
//!
//! All numbers are cycles for one element of b and one row of a:
//! `copy` to pack an element once, `packed` for a step in the kernel, and
//! `direct` for a step without a copy. The kernel always calculates
//! `tile` rows. Return the smallest number of rows for which packing is
//! faster, or None if it never is up to 1000 rows.
//!
//! This version forgets that the kernel cannot calculate a single row.
//!
//! Fails with: the tile was forgotten

pub struct Costs {
    pub copy: f64,
    pub packed: f64,
    pub direct: f64,
    pub tile: usize,
}

pub fn rows_to_pack(costs: &Costs) -> Option<usize> {
    let Costs { copy, packed, direct, .. } = *costs;
    (1..=1000_usize).find(|&m| {
        let m = m as f64;
        copy + m * packed < m * direct
    })
}
