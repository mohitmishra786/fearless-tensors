//! Four stories from the same prompt, with a coin.
#![forbid(unsafe_code)]

use ch16::{coin, draw};
use tensor::Cpu;
use tensor::testing::Rng;

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let files = ch16::open()?;
    let model = files.weights.model(&files.config)?;
    let prompt = files.words.encode("The cat");
    for (temperature, seed) in [(0.5, 1), (0.5, 2), (1.0, 1), (2.0, 3)]
    {
        let mut rng = Rng::new(seed);
        let choose =
            |s: &mut [f32]| draw(s, temperature, coin(&mut rng));
        let story = model.story(Cpu::detect(), &prompt, choose)?;
        let mut tokens = prompt.clone();
        for token in story.take(24) {
            tokens.push(token?);
        }
        println!("{temperature:.1}: {}\n", files.words.text(&tokens));
    }
    Ok(())
}
// ANCHOR_END: main
