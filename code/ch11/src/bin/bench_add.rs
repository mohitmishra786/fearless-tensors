//! What does it cost to add the tiles to `c`?
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch11::{Tile, add_by_slices, add_by_view};
use std::hint::black_box;
use tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    println!("version,m,n,tiles,ghz,{}", Summary::COLUMNS);
    let tile: Tile = black_box([[1e-9; 16]; 6]);
    // One block of c fits into L1, the other one does not.
    for [m, n] in [[96, 64], [126, 1040]] {
        let mut c = Tensor::<f32>::zeros(&[m, n])?;
        let tiles = m.div_ceil(6) * n.div_ceil(16);
        let view = time(|| {
            let mut c = black_box(&mut c).view_mut();
            for j in (0..n).step_by(16) {
                for i in (0..m).step_by(6) {
                    let tile = black_box(&tile);
                    add_by_view(&mut c, i, j, tile).unwrap();
                }
            }
        });
        println!("view,{m},{n},{tiles},{:.4},{view}", clock_ghz());
        let slices = time(|| {
            let c = black_box(&mut c).as_mut_slice();
            for j in (0..n).step_by(16) {
                for rows in c.chunks_mut(6 * n) {
                    add_by_slices(rows, n, j, black_box(&tile));
                }
            }
        });
        println!("slices,{m},{n},{tiles},{:.4},{slices}", clock_ghz());
    }
    Ok(())
}
