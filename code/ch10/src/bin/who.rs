//! Each row of a matrix is written by the thread that got it.
#![forbid(unsafe_code)]

use std::thread;
use tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    // ANCHOR: main
    let mut c = Tensor::<f32>::zeros(&[10, 6])?;
    let parts = c.view_mut().parts(0, 3);
    thread::scope(|s| {
        for (n, part) in parts.enumerate() {
            s.spawn(move || {
                part.into_iter().for_each(|x| *x = n as f32)
            });
        }
    });
    println!("{}", c.view());
    // ANCHOR_END: main
    Ok(())
}
