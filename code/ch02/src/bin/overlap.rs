//! Two columns as two slices that overlap. The numbers come out right,
//! and the program is wrong.

use std::slice;

// ANCHOR: overlap
struct Column<'a> {
    data: &'a mut [u32],
    columns: usize,
}

/// Columns `a` and `b` of a matrix.
fn two_columns(
    table: &mut [u32],
    columns: usize,
    a: usize,
    b: usize,
) -> (Column<'_>, Column<'_>) {
    assert!(a < b && b < columns && columns <= table.len());
    let (start, len) = (table.as_mut_ptr(), table.len());
    // SAFETY: not given. Both slices are inside of the table, but the
    // second one is a part of the first.
    let (a, b) = unsafe {
        (
            slice::from_raw_parts_mut(start.add(a), len - a),
            slice::from_raw_parts_mut(start.add(b), len - b),
        )
    };
    (Column { data: a, columns }, Column { data: b, columns })
}
// ANCHOR_END: overlap

impl Column<'_> {
    fn at(&mut self, i: usize) -> &mut u32 {
        &mut self.data[i * self.columns]
    }
}

fn main() {
    let mut table: Vec<u32> = (0..12).collect();
    let (mut a, mut b) = two_columns(&mut table, 4, 1, 3);
    for i in 0..3 {
        std::mem::swap(a.at(i), b.at(i));
    }
    println!("{table:?}");
}
