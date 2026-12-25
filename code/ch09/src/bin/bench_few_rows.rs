//! Products in which `a` has only a few rows.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Packed, matmul_rows};

const N: usize = 512;

fn main() {
    let mut rng = Rng::new(19);
    let mut packed = Packed::new();
    let b = rng.tensor(&[N, N]).unwrap();
    println!("version,m,n,ghz,{}", Summary::COLUMNS);
    for m in [1, 2, 4, 6, 8, 12, 24, 48, 96, 192] {
        let a = rng.tensor(&[m, N]).unwrap();
        let mut c = rng.tensor(&[m, N]).unwrap();
        for version in ["rows", "packed"] {
            let s = time(|| {
                let c = black_box(&mut c).view_mut();
                match version {
                    "rows" => matmul_rows(a.view(), b.view(), c),
                    _ => packed.matmul(a.view(), b.view(), c),
                }
                .unwrap()
            });
            println!("{version},{m},{N},{:.4},{s}", clock_ghz());
        }
    }
}
