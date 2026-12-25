//! Write a story. Usage: write [PROMPT [TOKENS]]
//! It ends when the model ends it, or when its cache is full.
#![forbid(unsafe_code)]

use std::io::{Write, stdout};
use tensor::model::largest;
use tensor::tokenizer::BEGIN;
use tensor::{Cpu, Pool, Split};

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let prompt = args.next().unwrap_or("Once upon a time".into());
    let count = args.next().map_or(Ok(usize::MAX), |n| n.parse())?;

    let files = ch16::open()?;
    let pool = Pool::all();
    let model = files.weights.model(&files.config)?;
    let model = model
        .map(|&matrix| Ok(Split { matrix, pool: &pool, small: 0 }))?;

    let prompt = files.words.encode(&prompt);
    let mut before = BEGIN;
    let mut show = |token| {
        let mut bytes = Vec::new();
        files.words.decode(before, token, &mut bytes);
        before = token;
        stdout().write_all(&bytes).and_then(|()| stdout().flush())
    };
    prompt.iter().skip(1).try_for_each(|&token| show(token))?;
    let story = model.story(Cpu::detect(), &prompt, |s| largest(s))?;
    for token in story.take(count) {
        match token? {
            BEGIN => break,
            token => show(token)?,
        }
    }
    println!();
    Ok(())
}
// ANCHOR_END: main
