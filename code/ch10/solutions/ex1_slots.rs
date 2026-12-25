//! `align(128)` makes the address of each slot a multiple of 128. The
//! size of a type is a multiple of its alignment, so the slot grows to
//! 128 bytes as well, and in a vector each one has its own two lines.
//!
//! A common wrong answer adds a field with 56 bytes. Then the slots are 64
//! bytes long, but the vector can begin in the middle of a line, and every
//! slot lies on two lines.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Default)]
#[repr(align(128))]
pub struct Slot {
    count: AtomicU64,
}

impl Slot {
    pub fn get(&self) -> u64 {
        self.count.load(Relaxed)
    }
}

pub fn count_all(threads: usize, steps: u64) -> Vec<Slot> {
    let slots: Vec<_> = (0..threads).map(|_| Slot::default()).collect();
    std::thread::scope(|s| {
        for slot in &slots {
            s.spawn(move || {
                for _ in 0..steps {
                    slot.count.fetch_add(1, Relaxed);
                }
            });
        }
    });
    slots
}
