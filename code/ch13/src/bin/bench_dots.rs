//! A dot product for each format: with rows in the first cache, and
//! with a matrix that is far larger than the last one.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch13::{bell, dot_f16c};
use std::hint::black_box;
use tensor::half::{from_bf16, from_f16, to_bf16, to_f16};
use tensor::testing::Rng;
use tensor::{Bytes, Cpu, QuantRow, Quantized, Tensor, TensorError};

const N: usize = 4096;

fn main() -> Result<(), TensorError> {
    println!("format,way,rows,n,ghz,{}", Summary::COLUMNS);
    for rows in [1, 16_384] {
        all(rows)?;
    }
    Ok(())
}

// ANCHOR: rows
/// The time for the products of all rows with one vector
fn rows(name: &str, rows: usize, mut dot: impl FnMut(usize) -> f32) {
    let s = time(|| {
        for i in 0..rows {
            black_box(dot(black_box(i)));
        }
    });
    println!("{name},{rows},{N},{:.4},{s}", clock_ghz());
}
// ANCHOR_END: rows

fn all(count: usize) -> Result<(), TensorError> {
    let mut rng = Rng::new(15);
    let few: Vec<f32> = (0..1 << 16).map(|_| bell(&mut rng)).collect();
    let a = Tensor::from_fn(&[count, N], |i| few[i % few.len()])?;
    let x: Vec<f32> = (0..N).map(|_| bell(&mut rng)).collect();
    let cpu = Cpu::detect();

    let (a_rows, _) = a.as_slice().as_chunks::<N>();
    rows("f32,library", count, |i| cpu.dot(&a_rows[i], &x).unwrap());

    let halves = |to: fn(f32) -> u16| -> Vec<u16> {
        a.as_slice().iter().map(|x| to(*x)).collect()
    };
    let bf16 = halves(to_bf16);
    let (bf16, _) = bf16.as_chunks::<N>();
    rows("bf16,library", count, |i| {
        cpu.dot_halves(&bf16[i], &x, from_bf16).unwrap()
    });
    let f16 = halves(to_f16);
    let (f16, _) = f16.as_chunks::<N>();
    rows("f16,library", count, |i| {
        cpu.dot_halves(&f16[i], &x, from_f16).unwrap()
    });
    if dot_f16c(&[], &[]).is_some() {
        rows("f16,F16C", count, |i| dot_f16c(&f16[i], &x).unwrap());
    }

    let a = Quantized::new(a.view())?;
    let mut numbers = vec![0; N];
    let scale = cpu.quantize(&x, &mut numbers)?;
    let x = QuantRow::new(&numbers, scale)?;
    for bytes in Bytes::all() {
        let name = format!("i8,{:?}", bytes.way());
        rows(&name, count, |i| {
            bytes.dot(a.row(i).unwrap(), x).unwrap()
        });
    }
    Ok(())
}
