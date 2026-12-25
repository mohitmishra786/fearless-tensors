//! Where the time of a token goes.
#![forbid(unsafe_code)]

use ch16::{Watched, open};
use std::cell::Cell;
use std::error::Error;
use std::time::{Duration, Instant};
use tensor::model::{Model, Rows, largest};
use tensor::tokenizer::BEGIN;
use tensor::{Cpu, Pool, Quantized, Split};

const COUNT: usize = 200;

// ANCHOR: clocks
/// The time in the products of each part
#[derive(Default)]
struct Clocks {
    attention: Cell<Duration>,
    hidden: Cell<Duration>,
    scores: Cell<Duration>,
}

impl Clocks {
    /// The clock for a matrix with this shape
    fn of(&self, shape: &[usize]) -> &Cell<Duration> {
        match shape {
            [32000, _] => &self.scores,
            [288, 288] => &self.attention,
            _ => &self.hidden,
        }
    }
}
// ANCHOR_END: clocks

/// Write a story, and print the time for a token in each part.
fn profile<M: Rows>(
    name: &str,
    model: &Model<'_, M>,
    clocks: &Clocks,
) -> Result<(), Box<dyn Error>> {
    let parts = [&clocks.attention, &clocks.hidden, &clocks.scores];
    parts.iter().for_each(|clock| clock.set(Duration::ZERO));
    let choose = |s: &mut [f32]| largest(s);
    let story = model.story(Cpu::detect(), &[BEGIN], choose)?;
    let start = Instant::now();
    for token in story.take(COUNT) {
        token?;
    }
    let total = start.elapsed();
    let parts = parts.map(Cell::get);
    let rest = total - parts.iter().sum::<Duration>();
    let names = ["attention", "hidden", "scores", "rest"];
    for (part, time) in names.iter().zip(parts.iter().chain([&rest])) {
        let time = time.as_nanos() as f64 / COUNT as f64;
        println!("{name},{part},{time:.0}");
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("version,part,ns");
    let files = open()?;
    let threads = Pool::all().threads();
    let pools = [
        ("split", Pool::all()),
        ("patient", Pool::with_spins(threads, 100_000)),
    ];
    let clocks = &Clocks::default();
    // ANCHOR: watch
    let model = files.weights.model(&files.config)?;
    let watched = model.map(|&matrix| {
        let time = clocks.of(matrix.shape());
        Ok(Watched { matrix, time })
    })?;
    profile("f32", &watched, clocks)?;
    // ANCHOR_END: watch
    for (name, pool) in &pools {
        let watched = model.map(|&matrix| {
            let time = clocks.of(matrix.shape());
            let matrix = Split { matrix, pool, small: 0 };
            Ok(Watched { matrix, time })
        })?;
        profile(&format!("f32 {name}"), &watched, clocks)?;
    }
    let numbers = model.map(|&m| Quantized::new(m))?;
    let watched = numbers.map(|m| {
        let time = clocks.of(m.shape());
        Ok(Watched { matrix: m.view(), time })
    })?;
    profile("8 bits", &watched, clocks)?;
    for (name, pool) in &pools {
        let watched = numbers.map(|m| {
            let time = clocks.of(m.shape());
            let matrix = Split { matrix: m.view(), pool, small: 0 };
            Ok(Watched { matrix, time })
        })?;
        profile(&format!("8 bits {name}"), &watched, clocks)?;
    }
    Ok(())
}
