//! Two rows of one matrix, with the standard library.
#![forbid(unsafe_code)]

fn main() {
    // ANCHOR: rows
    let mut table: Vec<u32> = (0..12).collect();
    let (above, below) = table.split_at_mut(8);
    above[..4].swap_with_slice(below); // rows 0 and 2
    // ANCHOR_END: rows
    println!("{table:?}");
}
