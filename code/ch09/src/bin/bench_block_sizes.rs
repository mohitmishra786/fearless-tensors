//! The sizes of the blocks once more, with the faster kernel.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time_few};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Blocks, Packed};

const N: usize = 1040;

fn main() {
    let mut rng = Rng::new(17);
    let mut random = || rng.tensor(&[N, N]).unwrap();
    let (a, b, mut c) = (random(), random(), random());
    println!("vary,size,n,ghz,{}", Summary::COLUMNS);
    let usual = Blocks::default();
    let depths = [16, 32, 64, 128, 256, 512, 1024]
        .map(|depth| ("depth", depth, Blocks { depth, ..usual }));
    let rows = [16, 32, 64, 128, 256, 512, 1024]
        .map(|rows| ("rows", rows, Blocks { rows, ..usual }));
    for (vary, size, blocks) in depths.into_iter().chain(rows) {
        let mut packed = Packed::with_blocks(blocks);
        let s = time_few(11, || {
            let c = black_box(&mut c).view_mut();
            packed.matmul(a.view(), b.view(), c).unwrap()
        });
        println!("{vary},{size},{N},{:.4},{s}", clock_ghz());
    }
}
