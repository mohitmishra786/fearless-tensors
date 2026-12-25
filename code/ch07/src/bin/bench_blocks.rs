//! The packed product with blocks of other sizes.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time_few};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Blocks, Cpu, Packed};

const N: usize = 1040;

fn main() {
    let mut rng = Rng::new(11);
    let mut random = || rng.tensor(&[N, N]).unwrap();
    let (a, b, mut c) = (random(), random(), random());
    println!("vary,size,n,ghz,{}", Summary::COLUMNS);
    let usual = Blocks::default();
    let sizes = [8, 16, 32, 64, 128, 256, 512, 1024];
    let depths =
        sizes.map(|depth| ("depth", depth, Blocks { depth, ..usual }));
    let rows =
        sizes.map(|rows| ("rows", rows, Blocks { rows, ..usual }));
    for (vary, size, blocks) in depths.into_iter().chain(rows) {
        let mut packed = Packed::with_blocks(blocks).on(Cpu::plain());
        let s = time_few(5, || {
            let c = black_box(&mut c).view_mut();
            packed.matmul(a.view(), b.view(), c).unwrap()
        });
        println!("{vary},{size},{N},{:.4},{s}", clock_ghz());
    }
}
