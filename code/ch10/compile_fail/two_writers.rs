//! Two threads want to write to the same matrix.

use std::thread;

// ANCHOR: main
fn main() {
    let mut c = [0.0_f32; 12];
    thread::scope(|s| {
        s.spawn(|| c[0] += 1.0);
        s.spawn(|| c[0] += 1.0);
    });
}
// ANCHOR_END: main
