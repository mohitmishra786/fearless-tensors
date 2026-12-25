//! The same kernel, compiled with and without the target features.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch09::cpus::{self, L};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Cpu, kernels};

fn main() {
    let cpu = Cpu::detect();
    let mut rng = Rng::new(18);
    let a = rng.tensor(&[256, 6]).unwrap();
    let b = rng.tensor(&[256, 2 * L]).unwrap();
    let (a, b) = (a.as_slice(), b.as_slice());
    println!("version,steps,ghz,{}", Summary::COLUMNS);
    let steps = 256 * 6 * 2 * L;
    let s = time(|| {
        cpus::flat::<{ 2 * L }, 6>(cpu, black_box(a), black_box(b))
    });
    println!("inside,{steps},{:.4},{s}", clock_ghz());
    let s = time(|| {
        kernels::tile::<6, { 2 * L }>(black_box(a), black_box(b))
    });
    println!("outside,{steps},{:.4},{s}", clock_ghz());
}
