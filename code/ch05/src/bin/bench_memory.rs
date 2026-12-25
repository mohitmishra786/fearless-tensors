//! The same loops on arrays that are larger than all caches.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch05::*;
use std::hint::black_box;
use tensor::testing::Rng;

/// 128 MiB of `f32` or `u32`
const N: usize = 1 << 25;
/// Indices in one list
const LIST: usize = 1 << 18;

fn main() {
    let x = vec![0.5_f32; N];
    let mut y = vec![0.25_f32; N];
    let (n, a) = black_box((N, 1e-3));
    println!("kernel,version,n,ghz,{}", Summary::COLUMNS);
    let row = |kernel: &str, version: &str, n: usize, s: Summary| {
        println!("{kernel},{version},{n},{:.4},{s}", clock_ghz());
    };
    type Axpy = fn(usize, f32, &[f32], &mut [f32]);
    let all: [(&str, Axpy); 6] = [
        ("index", axpy_index),
        ("resliced", axpy_resliced),
        ("zip", axpy_zip),
        ("chunks_exact", axpy_exact),
        ("as_chunks", axpy_chunks),
        ("unchecked", axpy_unchecked),
    ];
    for (version, f) in all {
        row("axpy", version, N, time(|| f(n, a, &x, &mut y)));
    }
    row("sum", "index", N, time(|| sum_index(n, &x)));
    row("sum", "unchecked", N, time(|| sum_unchecked(n, &x)));
    drop((x, y));

    let mut rng = Rng::new(6);
    let table: Vec<u32> = (0..N as u32).collect();
    let list: Vec<u32> =
        (0..LIST).map(|_| rng.below(N) as u32).collect();
    let s = time(|| gather_index(&table, black_box(&list)));
    row("gather", "index", LIST, s);
    let proven = Indices::new(&list);
    let s = time(|| proven.gather(black_box(&table)));
    row("gather", "unchecked", LIST, s);
}
