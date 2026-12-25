//! Three kernels. `measure.sh` builds this program in several ways.
#![forbid(unsafe_code)]

use bench::time;
use ch04::{axpy, sum_of_squares};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Tensor, matmul_plain};

fn main() {
    let build = std::env::args().nth(1).unwrap_or_default();
    let mut rng = Rng::new(1);
    let x: Vec<f32> = (0..1000).map(|_| rng.unit()).collect();
    let mut y = x.clone();
    let s = time(|| sum_of_squares(black_box(&x)));
    println!("{build},sum of squares,{s}");
    let s = time(|| axpy(black_box(1e-3), &x, black_box(&mut y)));
    println!("{build},axpy,{s}");
    let a = rng.tensor(&[64, 64]).unwrap();
    let b = rng.tensor(&[64, 64]).unwrap();
    let mut c = Tensor::zeros(&[64, 64]).unwrap();
    let s = time(|| matmul_plain(a.view(), b.view(), c.view_mut()));
    println!("{build},matmul 64,{s}");
}
