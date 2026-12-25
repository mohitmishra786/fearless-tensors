//! Change the last word and look which results change. With a mask that
//! is one word too long, a word sees the one that it has to guess.
#![forbid(unsafe_code)]

use tensor::Cpu;

// ANCHOR: mix
/// What each word collects if it sees `more` words after itself
fn collect(words: &[f32], more: usize) -> Vec<f32> {
    let one = |n: usize| {
        let seen = &words[..words.len().min(n + 1 + more)];
        let mut scores: Vec<f32> =
            seen.iter().map(|key| words[n] * key).collect();
        Cpu::detect().softmax(&mut scores);
        scores.iter().zip(seen).map(|(s, value)| s * value).sum()
    };
    (0..words.len()).map(one).collect()
}
// ANCHOR_END: mix

// ANCHOR: main
fn main() {
    for (name, more) in [("right", 0), ("off by one", 1)] {
        println!("{name}");
        for last in [0.5, 2.0] {
            let words = [1.0, -0.5, 0.8, last];
            println!("  last {last}: {:.3?}", collect(&words, more));
        }
    }
}
// ANCHOR_END: main
