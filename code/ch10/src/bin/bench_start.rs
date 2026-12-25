//! How long it takes to give work to other threads and wait for them.
#![forbid(unsafe_code)]

use bench::{Summary, clock_ghz, time};
use ch10::available;
use std::hint::black_box;
use std::thread;
use tensor::Pool;

fn main() {
    println!("way,threads,ghz,{}", Summary::COLUMNS);
    for threads in 2..=available() {
        let show = |way: &str, s: Summary| {
            println!("{way},{threads},{:.4},{s}", clock_ghz());
        };
        show(
            "spawn",
            time(|| {
                thread::scope(|s| {
                    for t in 1..threads {
                        s.spawn(move || black_box(t));
                    }
                })
            }),
        );
        for (way, spins) in [("sleep", 0), ("spin", 1000)] {
            let pool = Pool::with_spins(threads, spins);
            let job = |t| {
                black_box(t);
            };
            show(way, time(|| pool.run(&job)));
        }
        let rayon = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        show(
            "rayon",
            time(|| rayon.broadcast(|c| black_box(c.index())).len()),
        );
    }
}
