//! Dot products of short vectors, where the rest matters.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch08::wide::{arrays, filled, intrinsics};
use std::hint::black_box;
use tensor::Cpu;

fn main() {
    println!("version,n,ghz,{}", Summary::COLUMNS);
    let (x, y) = (vec![1.0; 256], vec![0.5; 256]);
    let cpu = Cpu::detect();
    type Dot = fn(Cpu, &[f32], &[f32]) -> Option<f32>;
    let versions: [(&str, Dot); 5] = [
        ("loop", |_, x, y| Some(ch08::dot(x, y))),
        ("plain", |_, x, y| Cpu::plain().dot(x, y).ok()),
        ("filled", filled::<8>),
        ("one by one", intrinsics::<8>),
        ("arrays", arrays::<8>),
    ];
    for n in [1, 4, 7, 8, 9, 15, 16, 31, 32, 63, 64, 65, 127, 128, 256]
    {
        let (x, y) = (&x[..n], &y[..n]);
        for (version, f) in versions {
            let s = time(|| f(cpu, black_box(x), black_box(y)));
            println!("{version},{n},{:.4},{s}", clock_ghz());
        }
    }
}
