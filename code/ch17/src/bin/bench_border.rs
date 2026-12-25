//! A product called from Rust, and through the C interface.

use bench::{Summary, time};
use fearless::{fl_matmul, fl_version};
use tensor::testing::Rng;
use tensor::{Cpu, Packed, Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    println!("way,n,{}", Summary::COLUMNS);
    println!("nothing,0,{}", time(|| fl_version()));
    let mut rng = Rng::new(17);
    for n in [4, 16, 64, 256] {
        let (a, b) = (rng.tensor(&[n, n])?, rng.tensor(&[n, n])?);
        let mut to = Tensor::zeros(&[n, n])?;
        let summary = time(|| {
            let mut packed = Packed::new().on(Cpu::detect());
            packed.matmul(a.view(), b.view(), to.view_mut())
        });
        println!("Rust,{n},{summary}");
        let (a, b) = (a.as_slice().as_ptr(), b.as_slice().as_ptr());
        let start = to.as_mut_slice().as_mut_ptr();
        // SAFETY: all three have n * n numbers, and nobody else uses
        // them.
        let summary =
            time(|| unsafe { fl_matmul(a, b, start, n, n, n) });
        println!("C,{n},{summary}");
    }
    Ok(())
}
