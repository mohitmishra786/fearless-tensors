//! Each thread has a counter of its own, some distance from the next.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time_few};
use ch10::available;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use tensor::Pool;

const STEPS: u64 = 2_000_000;

/// 16 counters that begin at a multiple of 128 bytes
#[derive(Default)]
#[repr(align(128))]
struct Lines([AtomicU64; 16]);

fn main() {
    println!("threads,distance,steps,ghz,{}", Summary::COLUMNS);
    for threads in 1..=available() {
        let pool = Pool::new(threads);
        for distance in [1, 2, 4, 8, 16, 32] {
            let lines: Vec<_> = (0..threads * distance)
                .map(|_| Lines::default())
                .collect();
            let s = time_few(21, || {
                pool.run(&|thread| {
                    // ANCHOR: count
                    let place = thread * distance;
                    let mine = &lines[place / 16].0[place % 16];
                    for _ in 0..STEPS {
                        // Only this thread writes to it.
                        mine.store(mine.load(Relaxed) + 1, Relaxed);
                    }
                    // ANCHOR_END: count
                });
            });
            println!(
                "{threads},{distance},{STEPS},{:.4},{s}",
                clock_ghz()
            );
        }
    }
}
