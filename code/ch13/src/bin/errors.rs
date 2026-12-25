//! What each format does to the numbers and to their dot products.
#![forbid(unsafe_code)]

use ch13::bell;
use tensor::half::{from_bf16, from_f16, to_bf16, to_f16};
use tensor::testing::Rng;
use tensor::{Cpu, TensorError};

const ROWS: usize = 200;
const N: usize = 4096;

fn main() -> Result<(), TensorError> {
    let quantized = |x: &[f32]| {
        let mut numbers = vec![0; x.len()];
        let scale = Cpu::detect().quantize(x, &mut numbers).unwrap();
        numbers.iter().map(|n| f32::from(*n) * scale).collect()
    };
    let same = |x: &[f32]| x.to_vec();
    println!("format  bytes  element, %  dot product, %");
    show("f16", 2, |x| from_f16(to_f16(x)), same);
    show("bf16", 2, |x| from_bf16(to_bf16(x)), same);
    show("i8", 1, |x| x, quantized);
    Ok(())
}

// ANCHOR: show
/// Both columns: the typical error (the root of the mean square) in
/// percent of the typical value
fn show(
    name: &str,
    bytes: usize,
    each: impl Fn(f32) -> f32,
    row: impl Fn(&[f32]) -> Vec<f32>,
) {
    let mut rng = Rng::new(14);
    let (mut elements, mut dots) = ([0.0; 2], [0.0; 2]);
    let add = |sums: &mut [f64; 2], exact: f64, found: f64| {
        sums[0] += (exact - found).powi(2);
        sums[1] += exact.powi(2);
    };
    for _ in 0..ROWS {
        let w: Vec<f32> = (0..N).map(|_| bell(&mut rng)).collect();
        let x: Vec<f32> = (0..N).map(|_| bell(&mut rng)).collect();
        let less: Vec<f32> = w.iter().map(|w| each(*w)).collect();
        let less = row(&less);
        let (mut exact, mut found) = (0.0, 0.0);
        for ((w, l), x) in w.iter().zip(&less).zip(&x) {
            let [w, l, x] = [*w, *l, *x].map(f64::from);
            add(&mut elements, w, l);
            exact += w * x;
            found += l * x;
        }
        add(&mut dots, exact, found);
    }
    let percent = |[a, b]: [f64; 2]| 100.0 * (a / b).sqrt();
    let (elements, dots) = (percent(elements), percent(dots));
    println!("{name:6}  {bytes:5}  {elements:10.3}  {dots:14.3}");
}
// ANCHOR_END: show
