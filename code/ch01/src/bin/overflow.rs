//! The size of a tensor from a damaged file. The result depends on the
//! build profile.
#![forbid(unsafe_code)]

use std::hint::black_box;
use tensor::Layout;

fn main() {
    // ANCHOR: bug
    let shape: [usize; 2] = black_box([(1 << 62) + 3, 4]);
    let count = shape[0] * shape[1];
    let buffer = vec![0.0_f32; count];
    println!("{shape:?} asks for {} elements", buffer.len());
    // ANCHOR_END: bug
    println!("Layout: {:?}", Layout::contiguous(&shape));
}
