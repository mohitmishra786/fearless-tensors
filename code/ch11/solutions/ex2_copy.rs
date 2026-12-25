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
//! The time of the kernel grows in steps of a whole tile. The other two
//! costs do not: b is copied once, and the direct way needs no tile. With
//! the numbers of chapter 9, one row costs 1.4 cycles with a copy and
//! 0.36 without one.

pub struct Costs {
    pub copy: f64,
    pub packed: f64,
    pub direct: f64,
    pub tile: usize,
}

pub fn rows_to_pack(costs: &Costs) -> Option<usize> {
    let Costs { copy, packed, direct, tile } = *costs;
    (1..=1000_usize).find(|&m| {
        let whole = m.next_multiple_of(tile);
        copy + whole as f64 * packed < m as f64 * direct
    })
}
