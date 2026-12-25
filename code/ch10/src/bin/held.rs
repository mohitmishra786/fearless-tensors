//! A lock that is held for longer than it looks.
#![forbid(unsafe_code)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::thread;
use std::time::Duration;

/// Counts how many threads work at the same time.
#[derive(Default)]
struct Watch {
    now: AtomicUsize,
    most: AtomicUsize,
}

impl Watch {
    fn work(&self) {
        let now = self.now.fetch_add(1, Relaxed) + 1;
        self.most.fetch_max(now, Relaxed);
        thread::sleep(Duration::from_millis(20));
        self.now.fetch_sub(1, Relaxed);
    }
}

fn four_threads(f: impl Fn(&Watch) + Sync) -> usize {
    let watch = Watch::default();
    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| f(&watch));
        }
    });
    watch.most.into_inner()
}

fn main() {
    let items = Mutex::new(0..12);
    let most = four_threads(|watch| {
        // ANCHOR: held
        while let Some(_item) = items.lock().unwrap().next() {
            watch.work();
        }
        // ANCHOR_END: held
    });
    println!("while let     {most} thread at a time");

    let items = Mutex::new(0..12);
    let most = four_threads(|watch| {
        // ANCHOR: free
        loop {
            let item = items.lock().unwrap().next();
            let Some(_item) = item else { break };
            watch.work();
        }
        // ANCHOR_END: free
    });
    println!("let, then if  {most} threads at a time");
}
