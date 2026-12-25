//! Tiles of many shapes, with panels that lie in L1.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch09::cpus::{self, L};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Cpu, Level};

const DEPTH: usize = 256;

fn row<T>(
    version: &str,
    [r, v]: [usize; 2],
    f: fn(Cpu, &[f32], &[f32]) -> Option<T>,
) {
    let cpu = Cpu::detect();
    let mut rng = Rng::new(15);
    let a = rng.tensor(&[DEPTH, r]).unwrap();
    let b = rng.tensor(&[DEPTH, v * L]).unwrap();
    let (a, b) = (a.as_slice(), b.as_slice());
    let s = time(|| f(cpu, black_box(a), black_box(b)));
    println!("{version},{r},{v},{L},{DEPTH},{:.4},{s}", clock_ghz());
}

macro_rules! shapes {
    ($($r:literal x $v:literal)*) => {$(
        row("arrays", [$r, $v], cpus::tile::<$v, $r>);
        row("flat", [$r, $v], cpus::flat::<{ $v * L }, $r>);
        row("intrinsics", [$r, $v], cpus::intrinsics::<$v, $r>);
    )*};
}

fn main() {
    if Cpu::detect().level() == Level::Plain {
        eprintln!("this processor has no AVX2 with FMA");
        return;
    }
    println!(
        "version,rows,vectors,lanes,depth,ghz,{}",
        Summary::COLUMNS
    );
    shapes!(1 x 1  2 x 1  4 x 1  6 x 1  8 x 1  12 x 1);
    shapes!(1 x 2  2 x 2  3 x 2  4 x 2  5 x 2  6 x 2  7 x 2  8 x 2);
    shapes!(1 x 3  2 x 3  3 x 3  4 x 3  5 x 3  6 x 3  8 x 3  9 x 3);
    shapes!(3 x 4  4 x 4  6 x 4  7 x 4);
    row("written", [4, 1], cpus::w4x1);
    row("written", [4, 2], cpus::w4x2);
    row("written", [6, 2], cpus::w6x2);
    row("written", [8, 2], cpus::w8x2);
    row("written", [4, 3], cpus::w4x3);
    row("written", [8, 3], cpus::w8x3);
}
