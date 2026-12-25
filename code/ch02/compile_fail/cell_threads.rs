//! Cells cannot be shared between threads.

use std::cell::Cell;
use std::thread;

fn main() {
    let mut table = [0.0_f32; 12];
    // ANCHOR: threads
    let cells = Cell::from_mut(&mut table[..]).as_slice_of_cells();
    thread::scope(|s| {
        s.spawn(|| cells[1].set(1.0));
        s.spawn(|| cells[3].set(3.0));
    });
    // ANCHOR_END: threads
}
