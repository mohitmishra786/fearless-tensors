//! A file with 28 bytes stops the program.
#![forbid(unsafe_code)]

use ch14::load_naive;
use tensor::testing::llama_file;

// ANCHOR: main
fn main() {
    let million = 1 << 20;
    let file = llama_file([million, 1, 1, 1, 1, million, 1], 0);
    println!("the file has {} bytes", file.len());
    let matrix = load_naive(&file);
    println!("the matrix has {} numbers", matrix.len());
}
// ANCHOR_END: main
