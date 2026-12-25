//! How often the model with 8 bits chooses the same token.
#![forbid(unsafe_code)]

use ch16::{PROMPTS, open};
use tensor::model::{Model, Rows, Text, largest};
use tensor::{Cpu, Quantized, Tensor, TensorError};

const COUNT: usize = 100;

/// The first tokens after a prompt
fn story<M: Rows>(
    model: &Model<'_, M>,
    prompt: &[usize],
) -> Result<Vec<usize>, TensorError> {
    let choose = |s: &mut [f32]| largest(s);
    model.story(Cpu::detect(), prompt, choose)?.take(COUNT).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let files = open()?;
    let exact = files.weights.model(&files.config)?;
    let numbers = exact.map(|&m| Quantized::new(m))?;
    let small = numbers.map(|m| Ok(m.view()))?;
    println!("prompt,same_story,same_choice");
    for (n, prompt) in PROMPTS.iter().enumerate() {
        let prompt = files.words.encode(prompt);
        let wanted = story(&exact, &prompt)?;
        let found = story(&small, &prompt)?;
        let pairs = wanted.iter().zip(&found);
        let until = pairs.take_while(|(a, b)| a == b).count();
        // ANCHOR: choices
        // Now both read the same text, and only the choice counts.
        let mut text = Text::new(&files.config)?;
        let mut scores = Tensor::zeros(&[1, files.config.words])?;
        let mut unread = prompt;
        let mut same = 0;
        for &token in &wanted {
            small.read(
                Cpu::detect(),
                &mut text,
                &unread,
                &mut scores,
            )?;
            same += usize::from(largest(scores.as_slice()) == token);
            unread = vec![token];
        }
        // ANCHOR_END: choices
        println!("{},{until},{same}", n + 1);
    }
    Ok(())
}
