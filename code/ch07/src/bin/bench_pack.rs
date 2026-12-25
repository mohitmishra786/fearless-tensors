//! What the copies cost: packing alone, and ways to fill the memory.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time, time_few};
use ch07::fill::{copy, extended, uninit, zeros};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Cpu, Packed, pack};

fn line(name: &str, n: usize, s: Summary) {
    println!("{name},{n},{:.4},{s}", clock_ghz());
}

fn main() {
    let mut rng = Rng::new(12);
    println!("version,n,ghz,{}", Summary::COLUMNS);

    // A block of 256 rows with 128 or 4096 columns
    for row in [128, 4096] {
        let n = 256 * row;
        let x = rng.tensor(&[256, row]).unwrap();
        let x = black_box(x.as_slice());
        line("zeros", n, time(|| zeros(x, row)));
        line("extended", n, time(|| extended(x, row)));
        line("uninit", n, time(|| uninit(x, row)));
        let mut to = vec![0.0; n];
        line("used again", n, time(|| copy(x, row, &mut to)));
    }

    // The two packing functions of the library
    let x = rng.tensor(&[256, 1024]).unwrap();
    let turned = x.view().transpose(0, 1).unwrap();
    let mut to = Vec::new();
    let n = 256 * 1024;
    line("rows", n, time(|| pack(x.view(), 8, &mut to).unwrap()));
    line("columns", n, time(|| pack(turned, 4, &mut to).unwrap()));

    // A new `Packed` for each product, or one for all
    for n in [16, 64, 256, 1040] {
        let mut random = || rng.tensor(&[n, n]).unwrap();
        let (a, b, mut c) = (random(), random(), random());
        let (a, b) = (a.view(), b.view());
        let packed = || Packed::new().on(Cpu::plain());
        let mut new =
            || packed().matmul(a, b, black_box(&mut c).view_mut());
        let s = if n < 512 { time(new) } else { time_few(5, &mut new) };
        line("new", n, s);
        let mut one = packed();
        let mut kept =
            || one.matmul(a, b, black_box(&mut c).view_mut());
        let s =
            if n < 512 { time(kept) } else { time_few(5, &mut kept) };
        line("kept", n, s);
    }
}
