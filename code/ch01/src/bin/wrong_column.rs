//! A column that does not exist, with and without a layout.
#![forbid(unsafe_code)]

use tensor::{Layout, TensorError, View};

fn main() -> Result<(), TensorError> {
    // ANCHOR: wrong
    let prices: Vec<f32> = (10..22).map(|n| n as f32).collect();
    let (columns, i, j) = (4, 0, 5); // a row has only 4 columns
    println!("slice: {}", prices[i * columns + j]);

    let table = View::new(&prices, Layout::contiguous(&[3, 4])?)?;
    println!("get: {:?}", table.get(&[i, j]));
    println!("index: {}", table[[i, j]]);
    // ANCHOR_END: wrong
    Ok(())
}
