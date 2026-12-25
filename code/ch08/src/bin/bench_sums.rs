//! Sums and dot products in safe Rust and with intrinsics.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch08::*;
use std::hint::black_box;
use tensor::Cpu;
use tensor::testing::Rng;

fn main() {
    let mut rng = Rng::new(13);
    let cpu = Cpu::detect();
    println!("kernel,version,n,ghz,{}", Summary::COLUMNS);
    for n in [2048, 32 << 20] {
        let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        let y: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        let u = vec![1_u32; n];
        let line = |kernel, version, s: Summary| {
            println!("{kernel},{version},{n},{:.4},{s}", clock_ghz());
        };
        line("sum", "u32", time(|| sum_whole(black_box(&u))));
        type Sum = fn(&[f32]) -> f32;
        let sums: [(&str, Sum); 4] = [
            ("f32", sum_loop),
            ("lanes", sum_lanes),
            ("algebraic", sum_algebraic),
            ("kahan", kahan),
        ];
        for (version, f) in sums {
            line("sum", version, time(|| f(black_box(&x))));
        }
        type Dot = fn(&[f32], &[f32]) -> f32;
        let dots: [(&str, Dot); 3] = [
            ("plain", dot),
            ("mul_add", dot_mul_add),
            ("algebraic", dot_algebraic),
        ];
        for (version, f) in dots {
            line(
                "dot",
                version,
                time(|| f(black_box(&x), black_box(&y))),
            );
        }
        type Wide = fn(Cpu, &[f32], &[f32]) -> Option<f32>;
        let wides: [(&str, Wide); 6] = [
            ("lanes", |_, x, y| Cpu::plain().dot(x, y).ok()),
            ("wide plain", wide::plain),
            ("wide mul_add", wide::mul_add),
            ("wide algebraic", wide::algebraic),
            ("arrays", wide::arrays::<8>),
            ("intrinsics", wide::intrinsics::<8>),
        ];
        for (version, f) in wides {
            let s = time(|| f(cpu, black_box(&x), black_box(&y)));
            line("dot", version, s);
        }
    }
}
