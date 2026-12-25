//! A function as an argument: known to the compiler, or behind a
//! pointer. And the cost of an index in two dimensions.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Tensor, TensorError, zip_with};

// ANCHOR: generic
#[inline(never)]
fn generic(x: &mut [f32], f: impl Fn(f32) -> f32) {
    x.iter_mut().for_each(|x| *x = f(*x));
}
// ANCHOR_END: generic

// ANCHOR: each
#[inline(never)]
fn dyn_each(x: &mut [f32], f: &dyn Fn(f32) -> f32) {
    x.iter_mut().for_each(|x| *x = f(*x));
}
// ANCHOR_END: each

// ANCHOR: slice
#[inline(never)]
fn dyn_slice(x: &mut [f32], f: &dyn Fn(&mut [f32])) {
    f(x);
}
// ANCHOR_END: slice

fn main() -> Result<(), TensorError> {
    println!("version,n,ghz,{}", Summary::COLUMNS);
    let show = |version: &str, n: usize, s: Summary| {
        println!("{version},{n},{:.4},{s}", clock_ghz());
    };
    let f = |x: f32| 0.5 * x + 0.5;
    for n in [16, 1024] {
        let mut x = vec![1.0_f32; n];
        let s = time(|| generic(black_box(&mut x), f));
        show("generic", n, s);
        let s = time(|| dyn_each(black_box(&mut x), black_box(&f)));
        show("dyn for each element", n, s);
        let all = |x: &mut [f32]| x.iter_mut().for_each(|x| *x = f(*x));
        let s = time(|| dyn_slice(black_box(&mut x), black_box(&all)));
        show("dyn for the slice", n, s);
    }

    let mut rng = Rng::new(2);
    let size = 128;
    let a = rng.tensor(&[size, size])?;
    let (row, column) = (rng.tensor(&[size])?, rng.tensor(&[size, 1])?);
    let mut c = Tensor::<f32>::zeros(&[size, size])?;
    let s = time(|| {
        let (a, row, c) = (a.view(), row.view(), black_box(&mut c));
        for i in 0..size {
            for j in 0..size {
                c[[i, j]] = a[[i, j]] + row[[j]];
            }
        }
    });
    show("index", size * size, s);
    for (name, b) in [("row", row), ("column", column)] {
        let s = time(|| {
            let c = black_box(&mut c).view_mut();
            zip_with(a.view(), b.view(), c, |a, b| a + b).unwrap();
        });
        show(name, size * size, s);
    }
    Ok(())
}
