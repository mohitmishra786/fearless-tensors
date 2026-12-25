//! The time for 100 tokens with each stage of the library.
#![forbid(unsafe_code)]

use bench::{Summary, time_few};
use ch16::{Loops, open};
use tensor::model::{Model, Rows, Text, largest};
use tensor::tokenizer::BEGIN;
use tensor::{Cpu, Pool, Quantized, Split, Tensor};

const COUNT: usize = 100;

/// Smaller products than this stay on one thread in some versions.
const LARGE: usize = 200_000;

fn show(stage: &str, threads: usize, s: Summary) {
    println!("{stage},{threads},{COUNT},{s}");
}

// ANCHOR: time
/// Write a story from nothing, always with the best token.
fn time<M: Rows>(model: &Model<'_, M>, cpu: Cpu) -> Summary {
    time_few(5, || {
        let choose = |s: &mut [f32]| largest(s);
        let story = model.story(cpu, &[BEGIN], choose).unwrap();
        story.take(COUNT).map(Result::unwrap).sum::<usize>()
    })
}
// ANCHOR_END: time

/// Read the whole text again for each token.
fn time_without_cache<M: Rows>(model: &Model<'_, M>) -> Summary {
    let mut scores = Tensor::zeros(&[1, model.config().words]).unwrap();
    let mut text = Text::new(model.config()).unwrap();
    time_few(1, || {
        let mut all = vec![BEGIN];
        for _ in 0..COUNT {
            text.back_to(0);
            model
                .read(Cpu::plain(), &mut text, &all, &mut scores)
                .unwrap();
            all.push(largest(scores.as_slice()));
        }
        all
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("stage,threads,tokens,{}", Summary::COLUMNS);
    let files = open()?;
    let pool = &Pool::all();
    let threads = pool.threads();
    let (plain, cpu) = (Cpu::plain(), Cpu::detect());
    let model = files.weights.model(&files.config)?;

    let loops = model.map(|&m| Ok(Loops(m)))?;
    show("loops without cache", 1, time_without_cache(&loops));
    show("loops", 1, time(&loops, plain));
    show("dot for every processor", 1, time(&model, plain));
    show("dot", 1, time(&model, cpu));
    for (name, small) in [("dot split", 0), ("dot split large", LARGE)]
    {
        let split = |&matrix| Ok(Split { matrix, pool, small });
        show(name, threads, time(&model.map(split)?, cpu));
    }
    // Threads that look for work a hundred times longer
    let patient = &Pool::with_spins(threads, 100_000);
    let split = |&matrix| Ok(Split { matrix, pool: patient, small: 0 });
    show("dot split patient", threads, time(&model.map(split)?, cpu));
    let numbers = model.map(|&m| Quantized::new(m))?;
    let model = numbers.map(|m| Ok(m.view()))?;
    show("8 bits", 1, time(&model, cpu));
    for (name, small) in
        [("8 bits split", 0), ("8 bits split large", LARGE)]
    {
        let split = |&matrix| Ok(Split { matrix, pool, small });
        show(name, threads, time(&model.map(split)?, cpu));
    }
    let split = |&matrix| Ok(Split { matrix, pool: patient, small: 0 });
    show(
        "8 bits split patient",
        threads,
        time(&model.map(split)?, cpu),
    );
    Ok(())
}
