//! The time for one new word, with the cache and without it.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time_few};
use ch15::{SMALL, random};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::transformer::Cache;
use tensor::{Cpu, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("version,words,ghz,{}", Summary::COLUMNS);
    let (cpu, c) = (Cpu::detect(), SMALL);
    let weights = random(&c)?;
    let layer = weights.layer(0)?;
    let mut rng = Rng::new(16);
    let mut cache = Cache::new(&c)?;
    for words in [1, 16, 64, 128, 256] {
        let x: Tensor<f32> = rng.tensor(&[words, c.dim])?;
        let last = &x.as_slice()[(words - 1) * c.dim..];
        let last = Tensor::from_slice(&[1, c.dim], last)?;
        let copy = |x: &Tensor<f32>| {
            Tensor::from_slice(x.shape(), x.as_slice()).unwrap()
        };
        // ANCHOR: versions
        let without = time_few(15, || {
            cache.back_to(0);
            let mut x = copy(&x);
            layer.forward(cpu, &c, &mut cache, &mut x).unwrap();
            black_box(x)
        });
        let with = time_few(15, || {
            cache.back_to(words - 1);
            let mut x = copy(&last);
            layer.forward(cpu, &c, &mut cache, &mut x).unwrap();
            black_box(x)
        });
        // ANCHOR_END: versions
        let ghz = clock_ghz();
        println!("without,{words},{ghz:.4},{without}");
        println!("with,{words},{ghz:.4},{with}");
    }
    Ok(())
}
