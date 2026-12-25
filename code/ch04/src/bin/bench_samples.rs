//! Single calls, from the first one on.
#![forbid(unsafe_code)]

use ch04::sum_of_squares;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    println!("call,ns");
    // ANCHOR: samples
    let x = vec![0.0_f32; 1 << 20];
    for call in 1..=100 {
        let start = Instant::now();
        black_box(sum_of_squares(black_box(&x)));
        println!("{call},{}", start.elapsed().as_nanos());
    }
    // ANCHOR_END: samples
}
