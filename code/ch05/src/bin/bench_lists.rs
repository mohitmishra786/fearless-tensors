//! 4096 picked floats, added up in lists of different lengths.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch05::*;
use std::hint::black_box;
use tensor::testing::Rng;

const N: usize = 1000;
const TOTAL: usize = 4096;

fn main() {
    let mut rng = Rng::new(7);
    let x: Vec<f32> = (0..N).map(|_| rng.unit()).collect();
    let list: Vec<u32> =
        (0..TOTAL).map(|_| rng.below(N) as u32).collect();
    println!("version,length,n,ghz,{}", Summary::COLUMNS);
    let print = |version: &str, length: usize, s: Summary| {
        println!("{version},{length},{TOTAL},{:.4},{s}", clock_ghz());
    };
    let x = black_box(&x[..]);
    for length in [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096] {
        let s = time(|| {
            for list in list.chunks(length) {
                black_box(gather_floats(x, list));
            }
        });
        print("index", length, s);
        let all: Vec<_> =
            list.chunks(length).map(Indices::new).collect();
        let s = time(|| {
            for list in &all {
                black_box(list.sum_floats(x));
            }
        });
        print("unchecked", length, s);
    }
}
