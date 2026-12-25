//! One large number, with a scale for the matrix or one for each row.
#![forbid(unsafe_code)]

use tensor::testing::Rng;
use tensor::{Cpu, QuantRow, Quantized, TensorError};

// ANCHOR: errors
/// The largest error in a row, in percent of its largest element
fn percent(x: &[f32], q: QuantRow<'_>) -> f32 {
    let back = q.numbers().iter().map(|n| f32::from(*n) * q.scale());
    let errors = x.iter().zip(back).map(|(x, y)| (x - y).abs());
    let size = x.iter().fold(0.0, |max: f32, x| max.max(x.abs()));
    100.0 * errors.fold(0.0, f32::max) / size
}
// ANCHOR_END: errors

// ANCHOR: main
fn main() -> Result<(), TensorError> {
    let mut a = Rng::new(13).tensor(&[4, 64])?;
    a[[2, 5]] = 40.0;

    let mut all = vec![0; a.as_slice().len()];
    let scale = Cpu::detect().quantize(a.as_slice(), &mut all)?;
    let by_row = Quantized::new(a.view())?;
    println!("row  one scale  scale per row");
    for i in 0..4 {
        let x = a.view().row(&[i])?;
        let one = QuantRow::new(&all[64 * i..][..64], scale)?;
        let (one, own) = (percent(x, one), percent(x, by_row.row(i)?));
        println!("{i:3}  {one:7.2} %  {own:11.2} %");
    }
    Ok(())
}
// ANCHOR_END: main
