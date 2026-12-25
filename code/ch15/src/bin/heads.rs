//! Six heads in one matrix, without a copy.
#![forbid(unsafe_code)]

use tensor::transformer::heads;
use tensor::{Tensor, TensorError};

// ANCHOR: main
fn main() -> Result<(), TensorError> {
    let keys: Tensor<f32> = Tensor::zeros(&[256, 288])?;
    let all = keys.view();
    let split = all.reshape(&[256, 6, 48])?;
    let heads = heads(all, 6)?;
    for v in [all, split, heads] {
        let (shape, strides) = (v.shape(), v.layout().strides());
        println!("{:14}  strides {strides:?}", format!("{shape:?}"));
    }
    let row = heads.row(&[2, 7])?;
    println!("head 2 of word 7 has {} numbers", row.len());
    Ok(())
}
// ANCHOR_END: main
