//! The same sum, measured in ways that go wrong and one that does not.
#![forbid(unsafe_code)]

use bench::{Summary, time};
use ch04::{boxed_elements, count_up, ignored, sum_of_squares};
use std::hint::black_box;

fn main() {
    let x: Vec<f32> = (0..1000).map(|n| n as f32 / 1000.0).collect();
    println!("case,n,{}", Summary::COLUMNS);
    let mut total: Vec<f64> =
        (0..51).map(|_| ignored(&x).as_nanos() as f64).collect();
    total.sort_by(f64::total_cmp);
    println!("1000 calls,1000,{}", Summary::of(total));
    // ANCHOR: cases
    let s = time(|| {
        sum_of_squares(&x);
    });
    println!("result ignored,1000,{s}");
    let s = time(|| sum_of_squares(&x));
    println!("result used,1000,{s}");
    let s = time(|| sum_of_squares(&[1.0, 2.0, 3.0, 4.0]));
    println!("constant input,4,{s}");
    let s = time(|| sum_of_squares(black_box(&[1.0, 2.0, 3.0, 4.0])));
    println!("hidden input,4,{s}");
    // ANCHOR_END: cases
    let s = time(|| boxed_elements(black_box(&x)));
    println!("every element hidden,1000,{s}");
    for n in [1000, 1_000_000] {
        let s = time(|| count_up(black_box(n)));
        println!("count up,{n},{s}");
    }
}
