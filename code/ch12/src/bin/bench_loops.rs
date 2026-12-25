//! Three functions of a slice: in three loops, in one, and in blocks.
#![forbid(unsafe_code)]

use bench::{SAMPLE_NS, Summary, clock_ghz, time, time_few};
use ch12::cut_if;
use std::hint::black_box;
use tensor::Cpu;

// ANCHOR: three
#[inline(always)]
fn scale(x: &mut [f32], a: f32) {
    x.iter_mut().for_each(|x| *x *= a);
}

#[inline(always)]
fn shift(x: &mut [f32], b: f32) {
    x.iter_mut().for_each(|x| *x += b);
}

#[inline(always)]
fn cut(x: &mut [f32]) {
    x.iter_mut().for_each(|x| *x = x.max(0.0));
}

#[inline(always)]
fn three_loops(x: &mut [f32], a: f32, b: f32) {
    scale(x, a);
    shift(x, b);
    cut(x);
}
// ANCHOR_END: three

// ANCHOR: one
#[inline(always)]
fn one_loop(x: &mut [f32], a: f32, b: f32) {
    x.iter_mut().for_each(|x| *x = (*x * a + b).max(0.0));
}
// ANCHOR_END: one

// ANCHOR: blocks
#[inline(always)]
fn in_blocks(x: &mut [f32], a: f32, b: f32) {
    x.chunks_mut(1024).for_each(|x| three_loops(x, a, b));
}
// ANCHOR_END: blocks

fn main() {
    println!("version,n,ghz,{}", Summary::COLUMNS);
    for n in [1 << 10, 1 << 13, 1 << 16, 1 << 19, 1 << 22, 1 << 25] {
        let mut x = vec![1.0_f32; n];
        show("three loops", &mut x, |x| three_loops(x, 0.5, 0.5));
        show("one loop", &mut x, |x| one_loop(x, 0.5, 0.5));
        show("in blocks", &mut x, |x| in_blocks(x, 0.5, 0.5));
        show("cut", &mut x, cut);
        show("cut with if", &mut x, cut_if);
    }
}

// ANCHOR: show
fn show(name: &str, x: &mut [f32], f: impl Fn(&mut [f32])) {
    let (cpu, n) = (Cpu::detect(), x.len());
    let mut run = || cpu.run(|| f(black_box(x)));
    let large = n as f64 > SAMPLE_NS;
    let s = if large { time_few(15, &mut run) } else { time(&mut run) };
    println!("{name},{n},{:.4},{s}", clock_ghz());
}
// ANCHOR_END: show
