//! Exercise 1. A line for each counter.
//!
//! Each thread counts in its own slot, but the slots are neighbours in a
//! vector. Change `Slot` so that two of them never share a cache line,
//! also on processors that load lines in pairs of 64 bytes.
//!
//! Fails with: two slots are only 8 bytes apart

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Default)]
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
