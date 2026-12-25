//! Two columns of one matrix, both for writing.

// ANCHOR: column
/// One column of a matrix that is stored row by row.
struct Column<'a> {
    data: &'a mut [f32], // from the first element to the end
    columns: usize,
}

impl Column<'_> {
    fn at(&mut self, i: usize) -> &mut f32 {
        &mut self.data[i * self.columns]
    }
}

fn column(table: &mut [f32], columns: usize, j: usize) -> Column<'_> {
    Column { data: &mut table[j..], columns }
}
// ANCHOR_END: column

fn main() {
    // ANCHOR: swap
    let mut table: Vec<f32> = (0..12).map(|n| n as f32).collect();
    let mut a = column(&mut table, 4, 1);
    let mut b = column(&mut table, 4, 3);
    for i in 0..3 {
        std::mem::swap(a.at(i), b.at(i));
    }
    // ANCHOR_END: swap
    println!("{table:?}");
}
