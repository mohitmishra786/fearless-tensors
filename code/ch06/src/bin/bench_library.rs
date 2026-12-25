//! The products of the library.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time, time_few};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{TensorError, View, ViewMut, matmul_plain, matmul_rows};

type Product = fn(
    View<'_, f32>,
    View<'_, f32>,
    ViewMut<'_, f32>,
) -> Result<(), TensorError>;

fn main() {
    let mut rng = Rng::new(9);
    println!("version,n,ghz,{}", Summary::COLUMNS);
    for n in [16, 32, 64, 128, 256, 512, 1024] {
        let mut random = || rng.tensor(&[n, n]).unwrap();
        let (a, b, mut c) = (random(), random(), random());
        let all: [(&str, Product); 2] =
            [("plain", matmul_plain), ("rows", matmul_rows)];
        for (name, f) in all {
            let mut run = || {
                let c = black_box(&mut c).view_mut();
                f(a.view(), b.view(), c).unwrap()
            };
            let s =
                if n < 256 { time(run) } else { time_few(5, &mut run) };
            println!("{name},{n},{:.4},{s}", clock_ghz());
        }
    }
}
