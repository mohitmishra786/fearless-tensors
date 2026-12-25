//! Products on the way from the loop order of chapter 6 to packing.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time, time_few};
use ch07::{blocked, tiles};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Cpu, Packed, matmul_rows};

fn main() {
    let mut rng = Rng::new(10);
    let mut packed = Packed::new().on(Cpu::plain());
    println!("version,n,ghz,{}", Summary::COLUMNS);
    for n in [16, 64, 256, 512, 1024, 1040, 2048, 2064, 3088] {
        let mut random = || rng.tensor(&[n, n]).unwrap();
        let (a, b, mut c) = (random(), random(), random());
        for version in ["rows", "blocked", "tiles", "packed"] {
            let (x, y) = (a.as_slice(), b.as_slice());
            let mut run = || {
                let c = black_box(&mut c);
                match version {
                    "rows" => {
                        matmul_rows(a.view(), b.view(), c.view_mut())
                            .unwrap()
                    }
                    "packed" => packed
                        .matmul(a.view(), b.view(), c.view_mut())
                        .unwrap(),
                    "blocked" => {
                        blocked(n, [64, 1024], x, y, c.as_mut_slice())
                    }
                    _ => tiles(n, [128, 256], x, y, c.as_mut_slice()),
                }
            };
            let s =
                if n < 512 { time(run) } else { time_few(3, &mut run) };
            println!("{version},{n},{:.4},{s}", clock_ghz());
        }
    }
}
