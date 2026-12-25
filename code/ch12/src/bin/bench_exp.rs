//! One exponential function in four builds, and two versions of
//! softmax.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch12::{exp_fused, softmax_naive};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Cpu, functions};

type Slices<'a> = &'a dyn Fn(&[f32], &mut [f32]);

#[inline(never)]
fn standard(x: &[f32], y: &mut [f32]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y = x.exp());
}

#[inline(never)]
fn plain(x: &[f32], y: &mut [f32]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y = functions::exp(*x));
}

fn main() {
    println!("version,n,ghz,{}", Summary::COLUMNS);
    let cpu = Cpu::detect();
    let show = |version: &str, n: usize, f: Slices| {
        let mut rng = Rng::new(12);
        let x: Vec<f32> = (0..n).map(|_| 10.0 * rng.unit()).collect();
        let mut y = vec![0.0; n];
        let s = time(|| f(black_box(&x), black_box(&mut y)));
        println!("{version},{n},{:.4},{s}", clock_ghz());
    };
    show("standard library", 1024, &standard);
    show("ours", 1024, &plain);
    show("ours in run", 1024, &|x, y| cpu.run(|| plain_in(x, y)));
    show("with mul_add", 1024, &|x, y| cpu.run(|| fused_in(x, y)));
    // The scores of a vocabulary with 32000 words
    show("copy", 32000, &|x, y| y.copy_from_slice(x));
    show("softmax naive", 32000, &|x, y| {
        y.copy_from_slice(x);
        softmax_naive(y);
    });
    show("softmax", 32000, &|x, y| {
        y.copy_from_slice(x);
        cpu.softmax(y);
    });
}

#[inline(always)]
fn plain_in(x: &[f32], y: &mut [f32]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y = functions::exp(*x));
}

#[inline(always)]
fn fused_in(x: &[f32], y: &mut [f32]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y = exp_fused(*x));
}
