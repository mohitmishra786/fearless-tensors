//! Two ways to the shape [heads, words, numbers]. One is wrong.
#![forbid(unsafe_code)]

use tensor::transformer::heads;
use tensor::{Tensor, TensorError};

// ANCHOR: main
fn main() -> Result<(), TensorError> {
    // 4 words with 6 numbers. Word 2 has the numbers 20 to 25.
    let number = |n: usize| (10 * (n / 6) + n % 6) as f32;
    let all = Tensor::from_fn(&[4, 6], number)?;

    let right = heads(all.view(), 2)?;
    let wrong = all.view().reshape(&[2, 4, 3])?;
    for (name, v) in [("right", right), ("wrong", wrong)] {
        println!("{name}: shape {:?}", v.shape());
        println!("  head 1 of word 2: {:?}", v.row(&[1, 2])?);
    }
    Ok(())
}
// ANCHOR_END: main
