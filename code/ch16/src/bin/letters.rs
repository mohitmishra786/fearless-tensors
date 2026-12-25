//! The same prompt in two ways: as pieces, and as single letters.
#![forbid(unsafe_code)]

use tensor::Cpu;
use tensor::model::largest;

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let files = ch16::open()?;
    let model = files.weights.model(&files.config)?;
    let prompt = "Lily and her dog";
    let letters = files.words.steps(prompt).next().unwrap_or_default();
    for mut tokens in [files.words.encode(prompt), letters] {
        println!(
            "{} tokens: {}",
            tokens.len(),
            files.words.text(&tokens)
        );
        let story =
            model.story(Cpu::detect(), &tokens, |s| largest(s))?;
        for token in story.take(24) {
            tokens.push(token?);
        }
        println!("{}\n", files.words.text(&tokens));
    }
    Ok(())
}
// ANCHOR_END: main
