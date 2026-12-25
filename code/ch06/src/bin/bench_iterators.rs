//! The sum of all elements of a matrix, with the loops written in
//! different ways.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use std::hint::black_box;
use tensor::{Tensor, View};

const N: usize = 256;

// ANCHOR: nested
fn nested(x: View<'_, u32>) -> u32 {
    let mut sum = 0_u32;
    for i in 0..x.shape()[0] {
        for x in x.row(&[i]).expect("rows without gaps") {
            sum = sum.wrapping_add(*x);
        }
    }
    sum
}
// ANCHOR_END: nested

// ANCHOR: pairs
fn elements(x: View<'_, u32>) -> impl Iterator<Item = &u32> {
    let rows = 0..x.shape()[0];
    rows.flat_map(move |i| x.row(&[i]).expect("rows without gaps"))
}

fn pulled(x: View<'_, u32>) -> u32 {
    let mut sum = 0_u32;
    for x in elements(x) {
        sum = sum.wrapping_add(*x);
    }
    sum
}

fn pushed(x: View<'_, u32>) -> u32 {
    elements(x).fold(0, |sum, x| sum.wrapping_add(*x))
}
// ANCHOR_END: pairs

fn any_layout(x: View<'_, u32>) -> u32 {
    x.iter().fold(0, |sum, x| sum.wrapping_add(*x))
}

fn main() {
    let x = Tensor::<u32>::zeros(&[N, N]).unwrap();
    println!("version,n,ghz,{}", Summary::COLUMNS);
    type Sum = fn(View<'_, u32>) -> u32;
    let all: [(&str, Sum); 4] = [
        ("nested", nested),
        ("for", pulled),
        ("fold", pushed),
        ("View::iter", any_layout),
    ];
    for (version, f) in all {
        let s = time(|| f(black_box(x.view())));
        println!("{version},{},{:.4},{s}", N * N, clock_ghz());
    }
}
