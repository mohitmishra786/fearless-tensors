// ANCHOR: main
#![feature(portable_simd)]
use std::simd::f32x16;

fn main() {
    let x = f32x16::splat(1.5);
    println!("{}", (x * x).as_array().len());
}
// ANCHOR_END: main
