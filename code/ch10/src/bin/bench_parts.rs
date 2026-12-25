//! One part for each thread, or several.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time_few};
use ch10::available;
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Blocks, Packed, Parallel, Pool};

const N: usize = 1040;

fn main() {
    let mut rng = Rng::new(25);
    let mut random = || rng.tensor(&[N, N]).unwrap();
    let (a, b, mut c) = (random(), random(), random());
    println!("threads,parts,n,ghz,{}", Summary::COLUMNS);
    for threads in 2..=available() {
        let pool = Pool::new(threads);
        for parts in [1, 2, 4, 8, 16, 32] {
            // Blocks that never cut a part once more
            let blocks = Blocks { rows: N, ..Blocks::default() };
            let packed = Packed::with_blocks(blocks);
            let mut product =
                Parallel::with(&pool, packed).tuned(parts, 0);
            let s = time_few(21, || {
                let c = black_box(&mut c).view_mut();
                product.matmul(a.view(), b.view(), c).unwrap()
            });
            println!("{threads},{parts},{N},{:.4},{s}", clock_ghz());
        }
    }
}
