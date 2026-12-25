//! The rotation of all queries and keys for one token.
#![forbid(unsafe_code)]

use bench::{Summary, time};
use tensor::testing::Rng;
use tensor::transformer::rotate;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("part,{}", Summary::COLUMNS);
    let mut x = Rng::new(16).tensor(&[1, 288])?;
    // Six layers, and in each one the queries and the keys
    let summary = time(|| {
        for _ in 0..2 * 6 {
            rotate(x.view_mut(), 48, 100).unwrap();
        }
    });
    println!("rotate,{summary}");
    Ok(())
}
