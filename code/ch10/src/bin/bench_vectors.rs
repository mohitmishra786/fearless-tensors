//! Dot products of short and of long vectors, with one to all threads.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time_few};
use ch10::available;
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Cpu, Pool};

/// All threads together calculate this many steps.
const STEPS: usize = 1 << 25;

fn main() {
    println!("place,len,threads,steps,ghz,{}", Summary::COLUMNS);
    let mut rng = Rng::new(27);
    let x = rng.tensor(&[STEPS]).unwrap();
    let y = rng.tensor(&[STEPS]).unwrap();
    let cpu = Cpu::detect();
    for (place, len) in [("L1", 2048), ("memory", STEPS)] {
        for threads in 1..=available() {
            let pool = Pool::new(threads);
            // Each thread has its own part, and reads it again and
            // again if it is short.
            let share = (len / threads).max(2048) / 16 * 16;
            let again = STEPS / threads / share;
            let s = time_few(15, || {
                pool.run(&|thread| {
                    let first = thread * share;
                    let x = &x.as_slice()[first..][..share];
                    let y = &y.as_slice()[first..][..share];
                    for _ in 0..again {
                        let _ = black_box(cpu.dot(black_box(x), y));
                    }
                });
            });
            let steps = threads * share * again;
            println!(
                "{place},{len},{threads},{steps},{:.4},{s}",
                clock_ghz()
            );
        }
    }
}
