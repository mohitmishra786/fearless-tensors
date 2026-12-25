//! The model against the reference program. The files come from
//! `tools/fetch-model.sh`.
use ch16::{PROMPTS, open};
use tensor::model::largest;
use tensor::{Cpu, Pool, Split};

/// The prompt and the tokens that `run.c` has written for it
fn reference(n: usize) -> (Vec<usize>, Vec<usize>) {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../results/ch16/output/reference.txt"
    );
    let text = std::fs::read_to_string(file).unwrap();
    let mut lines = text.lines().skip(2 * n);
    let mut numbers = || -> Vec<usize> {
        let line = lines.next().unwrap();
        line.split(' ').map(|n| n.parse().unwrap()).collect()
    };
    (numbers(), numbers())
}

// ANCHOR: proof
/// Every token has to be the one of the reference program.
#[test]
fn the_same_first_hundred_tokens() {
    let files = open().unwrap();
    let pool = Pool::all();
    let model = files.weights.model(&files.config).unwrap();
    let split = |&matrix| Ok(Split { matrix, pool: &pool, small: 0 });
    let model = model.map(split).unwrap();
    // A debug build is slow.
    let count = if cfg!(debug_assertions) { 10 } else { 100 };
    for (n, text) in PROMPTS.iter().enumerate() {
        let (prompt, tokens) = reference(n);
        assert_eq!(files.words.encode(text), prompt, "{text}");
        for cpu in [Cpu::plain(), Cpu::detect()] {
            let choose = |s: &mut [f32]| largest(s);
            let story = model.story(cpu, &prompt, choose).unwrap();
            let ours: Vec<_> =
                story.take(count).map(Result::unwrap).collect();
            assert_eq!(ours, tokens[..count], "{text}");
        }
    }
}
// ANCHOR_END: proof
