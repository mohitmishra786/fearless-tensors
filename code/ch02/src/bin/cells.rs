//! Two columns through shared cells.
#![forbid(unsafe_code)]

use std::cell::Cell;

// ANCHOR: column
/// One column of a matrix, as cells that others may see too.
struct Column<'a> {
    data: &'a [Cell<u32>],
    columns: usize,
}

impl Column<'_> {
    fn at(&self, i: usize) -> &Cell<u32> {
        &self.data[i * self.columns]
    }
}
// ANCHOR_END: column

fn main() {
    // ANCHOR: swap
    let mut table: Vec<u32> = (0..12).collect();
    let cells = Cell::from_mut(&mut table[..]).as_slice_of_cells();
    let a = Column { data: &cells[1..], columns: 4 };
    let b = Column { data: &cells[3..], columns: 4 };
    for i in 0..3 {
        a.at(i).swap(b.at(i));
    }
    println!("{table:?}");
    // ANCHOR_END: swap
}
