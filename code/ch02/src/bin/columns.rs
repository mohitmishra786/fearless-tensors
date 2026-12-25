//! Two columns through a view that can be split.
#![forbid(unsafe_code)]

use tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    // ANCHOR: swap
    let mut table = Tensor::from_fn(&[3, 4], |n| n as u32)?;
    let (mut left, mut right) = table.view_mut().split_at(1, 3)?;
    for i in 0..3 {
        std::mem::swap(&mut left[[i, 1]], &mut right[[i, 0]]);
    }
    println!("{:?}", table.as_slice());
    // ANCHOR_END: swap
    Ok(())
}
