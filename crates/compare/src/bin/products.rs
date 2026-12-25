//! Measure the products of one library. Each library gets a process of
//! its own, because threads that wait for work can disturb the next one.
//! Usage: products LIBRARY THREADS
#![forbid(unsafe_code)]

use bench::{clock_ghz, time, time_few};
use std::hint::black_box;
use tensor::testing::Rng;
use tensor::{Packed, Parallel, Pool, TensorError, View, ViewMut};

type Product = Box<
    dyn FnMut(
        View<'_, f32>,
        View<'_, f32>,
        ViewMut<'_, f32>,
    ) -> Result<(), TensorError>,
>;

fn product(library: &str, threads: usize) -> Product {
    match library {
        "tensor" if threads == 1 => {
            let mut packed = Packed::new();
            Box::new(move |a, b, c| packed.matmul(a, b, c))
        }
        "tensor" => {
            let mut parallel = Parallel::new(&Pool::new(threads));
            Box::new(move |a, b, c| parallel.matmul(a, b, c))
        }
        "matrixmultiply" => {
            // It never uses more than four threads.
            assert!(threads <= 4);
            // It reads the number once, before the first product.
            let set = std::env::var("MATMUL_NUM_THREADS");
            assert_eq!(set, Ok(threads.to_string()));
            Box::new(compare::gemm::matmul)
        }
        "faer" => Box::new(move |a, b, c| {
            compare::faer::matmul(threads, a, b, c)
        }),
        #[cfg(feature = "openblas")]
        "openblas" | "openblas-neon" => {
            compare::openblas::set_threads(threads);
            println!("# openblas: {}", compare::openblas::core_name());
            Box::new(compare::openblas::matmul)
        }
        #[cfg(feature = "c")]
        "c" => {
            let mut c =
                compare::c_library::Product::new(threads).unwrap();
            Box::new(move |a, b, c_| c.matmul(a, b, c_))
        }
        _ => panic!("{library} is not in this build"),
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [library, threads] = &args[..] else {
        panic!("usage: products LIBRARY THREADS");
    };
    let threads = threads.parse().expect("a number of threads");
    let mut product = product(library, threads);
    let mut rng = Rng::new(31);
    let square = [8, 16, 32, 64, 128, 256, 512, 1040, 2064];
    let square = square.map(|n| [n, n, n]);
    for [m, k, n] in square.into_iter().chain([[1, 512, 512]]) {
        let mut random = |m, n| rng.tensor(&[m, n]).unwrap();
        let (a, b, mut c) = (random(m, k), random(k, n), random(m, n));
        let mut f = || {
            let c = black_box(&mut c).view_mut();
            product(a.view(), b.view(), c).unwrap()
        };
        // Sleeping threads need a few milliseconds to find their cores,
        // so 15 single calls are enough for large products only.
        let large = m * k * n > 100_000_000;
        let s = if large { time_few(15, &mut f) } else { time(&mut f) };
        let ghz = clock_ghz();
        println!("{library},{threads},{m},{k},{n},{ghz:.4},{s}");
    }
}
