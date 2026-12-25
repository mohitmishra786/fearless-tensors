//! Two threads add to the same number, by force.

use std::thread;

// ANCHOR: race
/// A pointer that goes to any thread
struct Anywhere(*mut u64);

// SAFETY: none. This is the mistake.
unsafe impl Sync for Anywhere {}

impl Anywhere {
    fn add_one(&self) {
        // SAFETY: the pointer is valid, but another thread may write.
        unsafe { *self.0 += 1 }
    }
}

fn main() {
    let mut sum = 0;
    let shared = Anywhere(&mut sum);
    thread::scope(|s| {
        s.spawn(|| shared.add_one());
        s.spawn(|| shared.add_one());
    });
    println!("{sum}");
}
// ANCHOR_END: race
