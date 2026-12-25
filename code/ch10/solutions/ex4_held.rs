//! The guard of the lock lived until the end of the loop, so the first
//! thread did all the work, and the others waited for the lock. Now each
//! thread holds it for a single call of `next`.
//!
//! `let item = ...;` ends with a semicolon, and there the guard is
//! dropped. With `while let Some(item) = items.lock()...` it would live
//! until the end of the body, and nothing would be better.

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
                loop {
                    let item = items.lock().unwrap().next();
                    let Some(item) = item else { break };
                    f(item);
                }
            });
        }
    });
}
