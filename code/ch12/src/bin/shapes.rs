//! What a broadcast does to a layout.
use tensor::{Tensor, TensorError, zip_with};

fn main() -> Result<(), TensorError> {
    // ANCHOR: main
    let row = Tensor::from_slice(&[4], &[1.0, 2.0, 3.0, 4.0])?;
    let column = Tensor::from_slice(&[3, 1], &[10.0, 20.0, 30.0])?;
    for v in [row.view(), column.view()] {
        let large = v.broadcast(&[3, 4])?;
        println!("shape {:?} -> {:?}", v.shape(), large.shape());
        let (old, new) = (v.layout().strides(), large.layout());
        println!("strides {old:?} -> {:?}", new.strides());
    }

    let mut c = Tensor::zeros(&[3, 4])?;
    zip_with(row.view(), column.view(), c.view_mut(), |a, b| a + b)?;
    println!("{}", c.view());
    // ANCHOR_END: main
    Ok(())
}
