//! A stride of 0 for reading and for writing.
#![forbid(unsafe_code)]

use tensor::{Layout, TensorError, View, ViewMut};

fn main() -> Result<(), TensorError> {
    // ANCHOR: zero
    let mut row = [5, 6, 7];
    let repeated = Layout::with_strides(&[2, 3], &[0, 1], 0)?;
    println!("{}", View::new(&row, repeated)?);
    match ViewMut::new(&mut row, repeated) {
        Ok(_) => println!("a view for writing"),
        Err(error) => println!("refused: {error}"),
    }
    // ANCHOR_END: zero
    Ok(())
}
