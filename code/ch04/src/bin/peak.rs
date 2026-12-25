//! Multiply-adds per cycle, in loops without memory.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch04::{LANES, from_arrays, many_sums, one_sum};
use std::hint::black_box;

const STEPS: usize = 10_000;

fn main() {
    let (a, b) = black_box((0.5, 0.25));
    println!("loop,floats,ghz,{}", Summary::COLUMNS);
    for _ in 0..3 {
        // ANCHOR: main
        let ghz = clock_ghz();
        let start = black_box([[0.0; LANES]; 1]);
        let s = time(|| one_sum(STEPS, a, b, start));
        println!("one sum,{LANES},{ghz:.3},{s}");
        let start = black_box([[0.0; 8]; 12]);
        let s = time(|| many_sums(STEPS, a, b, start));
        println!("12 sums,96,{ghz:.3},{s}");
        // ANCHOR_END: main
        let start = black_box([[0.0; 4]; 24]);
        let s = time(|| from_arrays(STEPS, &[a; 4], &[b; 4], start));
        println!("from arrays,96,{ghz:.3},{s}");
    }
}
