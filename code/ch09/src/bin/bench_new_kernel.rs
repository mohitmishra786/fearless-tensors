//! The packed product with the old kernel and with the new one.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time, time_few};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Cpu, Packed, matmul_rows};

fn main() {
    let mut rng = Rng::new(16);
    let mut plain = Packed::new().on(Cpu::plain());
    let mut packed = Packed::new();
    println!("version,n,ghz,{}", Summary::COLUMNS);
    for n in [16, 32, 64, 128, 256, 512, 1024, 1040, 2064, 3088] {
        let mut random = || rng.tensor(&[n, n]).unwrap();
        let (a, b, mut c) = (random(), random(), random());
        for version in ["rows", "plain", "packed"] {
            let mut run = || {
                let (a, b) = (a.view(), b.view());
                let c = black_box(&mut c).view_mut();
                match version {
                    "rows" => matmul_rows(a, b, c),
                    "plain" => plain.matmul(a, b, c),
                    _ => packed.matmul(a, b, c),
                }
                .unwrap()
            };
            let s =
                if n < 512 { time(run) } else { time_few(5, &mut run) };
            println!("{version},{n},{:.4},{s}", clock_ghz());
        }
    }
}
