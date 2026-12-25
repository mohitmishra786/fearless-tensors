//! How fine is the clock, and what does it cost to look at it?
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use std::time::Instant;

fn main() {
    println!("what,{}", Summary::COLUMNS);
    println!("one call of now,{}", time(Instant::now));
    // ANCHOR: tick
    let ticks = (0..1001).map(|_| {
        let start = Instant::now();
        loop {
            let passed = start.elapsed().as_nanos();
            if passed > 0 {
                break passed as f64;
            }
        }
    });
    println!("smallest difference,{}", Summary::of(ticks.collect()));
    // ANCHOR_END: tick
    let ghz = (0..21).map(|_| clock_ghz()).collect();
    println!("cycles per ns,{}", Summary::of(ghz));
}
