//! The transpose of a 1024 x 1024 matrix, for many lengths of a row.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time_few};
use ch06::transpose;
use std::hint::black_box;

const N: usize = 1024;

fn main() {
    println!("row,n,ghz,{}", Summary::COLUMNS);
    let ghz = clock_ghz();
    for row in (N..=N + 128).step_by(8) {
        let x = vec![1.0_f32; N * row];
        let mut y = vec![0.0_f32; N * row];
        let s =
            time_few(15, || transpose(N, row, &x, black_box(&mut y)));
        println!("{row},{},{ghz:.4},{s}", N * N);
    }
}
