//! `std::simd`, AMX and SVE next to the kernels of the library, from L1
#![forbid(unsafe_code)]

use app_b::{Avx512, place};
use bench::{Summary, clock_ghz, time};
use nightly::portable;
use std::hint::black_box;
use tensor::Cpu;
use tensor::testing::Rng;

fn row<R>(what: &str, version: &str, n: usize, f: impl FnMut() -> R) {
    let s = time(f);
    println!("{what},{version},{n},{:.4},{s}", clock_ghz());
}

fn main() {
    println!("what,version,n,ghz,{}", Summary::COLUMNS);
    let mut rng = Rng::new(5);
    let mut numbers = |n| rng.tensor(&[n]).unwrap();
    let cpu = Cpu::detect();
    let n = 3072;
    let (x, y) = (numbers(n + 32), numbers(n + 32));
    let x = place(x.as_slice(), n, 0);
    let y = place(y.as_slice(), n, 0);
    row("dot", "library", n, || cpu.dot(black_box(x), black_box(y)));
    row("dot", "portable", n, || {
        let (x, y) = (black_box(x), black_box(y));
        cpu.run(
            #[inline(always)]
            || portable::dot(x, y),
        )
    });
    if let Some(wide) = Avx512::detect() {
        row("dot", "avx512", n, || {
            wide.dot(black_box(x), black_box(y))
        });
        row("dot", "portable avx512", n, || {
            let (x, y) = (black_box(x), black_box(y));
            wide.run(
                #[inline(always)]
                || portable::dot(x, y),
            )
        });
    }
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    bytes();
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    masks(cpu, x, y);
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn masks(cpu: Cpu, x: &[f32], y: &[f32]) {
    let Some(sve) = nightly::sve::Sve::detect() else { return };
    let n = x.len();
    row("dot", "sve", n, || sve.dot(black_box(x), black_box(y)));
    for n in [1, 7, 15, 16, 17, 31, 33, 63] {
        let (x, y) = (&x[..n], &y[..n]);
        row("rest", "library", n, || {
            cpu.dot(black_box(x), black_box(y))
        });
        row("rest", "sve", n, || sve.dot(black_box(x), black_box(y)));
    }
}

/// 32 rows times 32 columns with a depth of 512
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn bytes() {
    use nightly::amx::{Amx, Groups, Rows};
    use tensor::{Bytes, Quantized};
    let mut rng = Rng::new(6);
    let count = 32 * 32 * 512;
    let mut quantized =
        || Quantized::new(rng.tensor(&[32, 512]).unwrap().view());
    let (a, b) = (quantized().unwrap(), quantized().unwrap());
    let bytes = Bytes::detect();
    row("bytes", &format!("{:?}", bytes.way()), count, || {
        let mut sum = 0.0;
        for i in 0..32 {
            for j in 0..32 {
                let (a, b) = (black_box(&a), black_box(&b));
                let (a, b) = (a.row(i), b.row(j));
                sum += bytes.dot(a.unwrap(), b.unwrap()).unwrap();
            }
        }
        sum
    });
    if let Some(amx) = Amx::detect() {
        let a: Vec<Rows> = vec![[[3; 64]; 16]; 16];
        let b: Vec<Groups> = vec![[[-5; 64]; 16]; 16];
        let (a, b) = (a.split_at(8), b.split_at(8));
        row("bytes", "Amx", count, || {
            amx.product(black_box([a.0, a.1]), black_box([b.0, b.1]))
        });
    }
}
