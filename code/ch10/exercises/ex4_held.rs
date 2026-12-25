//! Exercise 4. Four threads that work like one.
//!
//! The threads take items from one iterator behind a lock. All results are
//! right, but the program is not faster than with a single thread. Find
//! out why, and repair it.
//!
//! Fails with: only one thread worked at a time

use std::sync::Mutex;

pub fn for_all<I: Iterator + Send>(
    threads: usize,
    items: I,
    f: impl Fn(I::Item) + Sync,
) {
    let items = Mutex::new(items);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut items = items.lock().unwrap();
                for item in items.by_ref() {
                    f(item);
                }
            });
        }
    });
}
