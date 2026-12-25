//! An ordinary thread may live longer than the function that starts it.

use std::thread;

// ANCHOR: main
fn clear(row: &mut [f32]) {
    let other = thread::spawn(|| row.fill(0.0));
    other.join().unwrap();
}
// ANCHOR_END: main

fn main() {
    clear(&mut [1.0; 6]);
}
