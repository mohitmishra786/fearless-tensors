//! A dot product in L1 with 1 to 12 registers for sums.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch08::wide::{LANES, arrays, intrinsics};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Cpu, Level};

type Dot = fn(Cpu, &[f32], &[f32]) -> Option<f32>;

/// Both versions with these numbers of sums
macro_rules! versions {
    ($($n:literal)*) => {
        [$(($n, "intrinsics", intrinsics::<$n> as Dot),
           ($n, "arrays", arrays::<$n> as Dot)),*]
    };
}

fn main() {
    let cpu = Cpu::detect();
    if cpu.level() == Level::Plain {
        eprintln!("this processor has no AVX2 with FMA");
        return;
    }
    // The elements of a tensor begin at a multiple of 64 bytes. With a
    // shift of 1 float, every second or fourth load crosses a line.
    let n = 3072;
    let mut rng = Rng::new(14);
    let mut random = || rng.tensor(&[n + 1]).unwrap();
    let (x, y) = (random(), random());
    println!("version,sums,shift,lanes,n,ghz,{}", Summary::COLUMNS);
    for (sums, version, f) in versions!(1 2 3 4 5 6 7 8 9 10 11 12) {
        for shift in [0, 1] {
            let x = &x.as_slice()[shift..][..n];
            let y = &y.as_slice()[shift..][..n];
            let s = time(|| f(cpu, black_box(x), black_box(y)));
            let ghz = clock_ghz();
            println!(
                "{version},{sums},{shift},{LANES},{n},{ghz:.4},{s}"
            );
        }
    }
}
