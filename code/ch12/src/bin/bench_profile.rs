//! The largest error of the sum with 4 to 7 terms, by the distance of r
//! from 0. The range of r is cut into 28 parts.
#![forbid(unsafe_code)]

use ch12::{taylor, ulps};

const PARTS: usize = 28;
const SAMPLES: usize = 100_000;

fn main() {
    println!("terms,r,max_ulps");
    show("4", taylor::<4>);
    show("5", taylor::<5>);
    show("6", taylor::<6>);
    show("7", taylor::<7>);
}

fn show(terms: &str, f: fn(f32) -> f32) {
    let half = std::f32::consts::LN_2 / 2.0;
    for part in 0..PARTS {
        let width = 2.0 * half / PARTS as f32;
        let start = -half + part as f32 * width;
        let error = |n| {
            let r = start + width * n as f32 / SAMPLES as f32;
            ulps(f(r), f64::from(r).exp())
        };
        let max = (0..SAMPLES).map(error).fold(0.0, f64::max);
        println!("{terms},{:.4},{max:.4}", start + width / 2.0);
    }
}
