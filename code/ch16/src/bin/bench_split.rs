//! One product with a vector, on one thread and on all.
#![forbid(unsafe_code)]

use bench::{Summary, time};
use tensor::model::Rows;
use tensor::testing::Rng;
use tensor::{Cpu, Pool, Quantized, Split, Tensor, View};

fn run(m: impl Rows, x: View<'_, f32>) -> Summary {
    let mut to = Tensor::zeros(&[1, m.rows()]).unwrap();
    time(|| m.times(Cpu::detect(), x, to.view_mut()).unwrap())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("numbers,rows,columns,threads,{}", Summary::COLUMNS);
    let pool = &Pool::all();
    let threads = pool.threads();
    let mut rng = Rng::new(16);
    for (rows, columns) in
        [(288, 288), (768, 288), (288, 768), (32000, 288)]
    {
        let m = rng.tensor(&[rows, columns])?;
        let small = Quantized::new(m.view())?;
        let x = rng.tensor(&[1, columns])?;
        let show = |name: &str, threads: usize, s: Summary| {
            println!("{name},{rows},{columns},{threads},{s}");
        };
        let (matrix, x) = (m.view(), x.view());
        show("f32", 1, run(matrix, x));
        show("f32", threads, run(Split { matrix, pool, small: 0 }, x));
        let matrix = small.view();
        show("i8", 1, run(matrix, x));
        show("i8", threads, run(Split { matrix, pool, small: 0 }, x));
    }
    Ok(())
}
