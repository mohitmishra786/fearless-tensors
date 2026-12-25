//! Two halves of a matrix, written by two threads.
#![forbid(unsafe_code)]

use std::thread;
use tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    // ANCHOR: threads
    let mut table = Tensor::<u32>::zeros(&[3, 4])?;
    let (left, right) = table.view_mut().split_at(1, 2)?;
    thread::scope(|s| {
        s.spawn(|| left.into_iter().for_each(|x| *x = 1));
        s.spawn(|| right.into_iter().for_each(|x| *x = 2));
    });
    println!("{}", table.view());
    // ANCHOR_END: threads
    Ok(())
}
