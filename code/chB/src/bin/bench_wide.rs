//! AVX-512 next to the kernels of the library, from L1
#![forbid(unsafe_code)]

use app_b::{Avx512, place, tile_before};
use bench::{Summary, clock_ghz, time};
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
    let (cpu, wide) = (Cpu::detect(), Avx512::detect());

    let n = 3072;
    let (a, b) = (numbers(n + 32), numbers(n + 32));
    let (a, b) = (a.as_slice(), b.as_slice());
    for (what, offset) in [("dot", 4), ("aligned", 0)] {
        let (x, y) = (place(a, n, offset), place(b, n, offset));
        row(what, "library", n, || cpu.dot(black_box(x), black_box(y)));
        if let Some(w) = wide {
            row(what, "avx512", n, || {
                w.dot(black_box(x), black_box(y))
            });
        }
    }
    let (x, y) = (place(a, n, 4), place(b, n, 4));

    // `n` is the number of multiplications.
    let depth = 128;
    let (a, b) = (numbers(14 * depth + 16), numbers(33 * depth));
    let (a, b) = (a.as_slice(), place(b.as_slice(), 32 * depth, 0));
    let (a6, b16) = (&a[..6 * depth], &b[..16 * depth]);
    row("tile", "library", 6 * 16 * depth, || {
        tile_before(cpu, black_box(a6), black_box(b16))
    });
    macro_rules! tiles {
        ($w:ident, $version:literal, $f:ident: $($r:literal)*) => {$(
            row($version, stringify!($r), $r * 32 * depth, || {
                $w.$f::<$r>(black_box(&a[..$r * depth]), black_box(b))
            });
        )*};
    }
    if let Some(w) = wide {
        tiles!(w, "flat", tile: 4 6 8 10 12 13 14);
        tiles!(w, "registers", registers: 4 6 8 10 12 13 14);
        tiles!(w, "intrinsics", intrinsics: 4 6 8 10 12 13 14);
    }

    let Some(w) = wide else { return };
    for n in [1, 7, 15, 16, 17, 31, 33, 63] {
        let (x, y) = (&x[..n], &y[..n]);
        row("rest", "library", n, || {
            cpu.dot(black_box(x), black_box(y))
        });
        row("rest", "loop", n, || w.dot(black_box(x), black_box(y)));
        row("rest", "mask", n, || {
            w.dot_mask(black_box(x), black_box(y))
        });
    }
}
