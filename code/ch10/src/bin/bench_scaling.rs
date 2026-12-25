//! The matrix product with one to all threads.
#![forbid(unsafe_code)]

use bench::{SAMPLE_NS, Summary, clock_ghz, time, time_few};
use ch10::{available, scoped, with_rayon};
use std::hint::black_box;
use std::sync::Mutex;
use tensor::testing::Rng;
use tensor::{Packed, Parallel, Pool, TensorError, ViewMut};

fn main() {
    println!("version,threads,n,ghz,{}", Summary::COLUMNS);
    let mut rng = Rng::new(23);
    for n in [16, 32, 48, 64, 96, 128, 256, 512, 1040, 2064] {
        let mut random = || rng.tensor(&[n, n]).unwrap();
        let (a, b, mut c) = (random(), random(), random());
        let (a, b) = (a.view(), b.view());
        for threads in 1..=available() {
            let mut show = |version: &str, f: &mut Product<'_>| {
                let mut f = || f(black_box(&mut c).view_mut()).unwrap();
                let large = n as f64 * n as f64 * n as f64 > SAMPLE_NS;
                let s = if large {
                    time_few(15, &mut f)
                } else {
                    time(&mut f)
                };
                let ghz = clock_ghz();
                println!("{version},{threads},{n},{ghz:.4},{s}");
            };
            let mut own: Vec<_> =
                (0..threads).map(|_| Packed::new()).collect();
            show("scoped", &mut |c| scoped(&mut own, a, b, c));

            let pool = Pool::new(threads);
            let mut parallel = Parallel::new(&pool).tuned(16, 0);
            show("pool", &mut |c| parallel.matmul(a, b, c));
            drop((parallel, pool));

            let rayon = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let own: Vec<_> = (0..threads)
                .map(|_| Mutex::new(Packed::new()))
                .collect();
            show("rayon", &mut |c| {
                rayon.install(|| with_rayon(&own, a, b, c))
            });
        }
    }
}

type Product<'a> =
    dyn FnMut(ViewMut<'_, f32>) -> Result<(), TensorError> + 'a;
