//! A tokenizer with a small vocabulary, and a small model with random
//! weights, in all kinds of matrices.
use tensor::llama::{self, Config, Weights};
use tensor::model::{Rows, Text, largest};
use tensor::testing::{Rng, llama_file};
use tensor::tokenizer::{BEGIN, Tokenizer};
use tensor::{Cpu, FileError, Pool, Quantized, Split, Tensor};

/// A vocabulary: three signs, 256 bytes, and these pieces
const PIECES: [(&str, f32); 9] = [
    (" ", -1.0),
    ("a", -2.0),
    ("b", -3.0),
    ("c", -4.0),
    ("ab", -6.0),
    ("bc", -5.0),
    (" a", -9.0),
    ("abc", -8.0),
    (" abc", -7.0),
];

fn vocabulary() -> Vec<u8> {
    let signs = ["<unk>", "\n<s>\n", "\n</s>\n"].map(String::from);
    let bytes = (0..256).map(|b| format!("<0x{b:02X}>"));
    let all = signs.into_iter().chain(bytes).map(|s| (s, 0.0));
    let ours = PIECES.map(|(piece, score)| (piece.to_string(), score));
    let mut file = 6_i32.to_le_bytes().to_vec();
    for (piece, score) in all.chain(ours) {
        file.extend(score.to_le_bytes());
        file.extend((piece.len() as i32).to_le_bytes());
        file.extend(piece.as_bytes());
    }
    file
}

fn words() -> Tokenizer {
    Tokenizer::parse(&vocabulary(), 259 + PIECES.len()).unwrap()
}

/// The token of one of our pieces
fn token(piece: &str) -> usize {
    259 + PIECES.iter().position(|(p, _)| *p == piece).unwrap()
}

#[test]
fn the_best_pair_first() {
    let words = words();
    // "bc" has a better score than "ab", so it is joined first.
    let steps: Vec<_> = words.steps("abc").collect();
    let [space, a, b, c] = [" ", "a", "b", "c"].map(token);
    assert_eq!(steps[0], [BEGIN, space, a, b, c]);
    assert_eq!(steps[1], [BEGIN, space, a, token("bc")]);
    assert_eq!(steps[2], [BEGIN, space, token("abc")]);
    assert_eq!(steps[3], [BEGIN, token(" abc")]);
    assert_eq!(steps.len(), 4);
    assert_eq!(words.encode(""), [BEGIN]);
}

#[test]
fn the_way_back() {
    let words = words();
    for text in ["", "a", "abcab", " b", "Zoë\n", "日本 c"] {
        let tokens = words.encode(text);
        assert_eq!(words.text(&tokens), text, "{tokens:?}");
    }
    // "ë" has no token, so its two bytes stand for it.
    let bytes = [3 + 0xc3, 3 + 0xab];
    assert_eq!(words.encode("ë")[2..], bytes);
    assert_eq!(words.text(&[BEGIN, bytes[0]]), "\u{fffd}");
    // A number that is no token has no text.
    assert_eq!(words.text(&[BEGIN, 9999, usize::MAX]), "");
}

#[test]
fn broken_vocabularies() {
    let file = vocabulary();
    let count = 259 + PIECES.len();
    let step = if cfg!(miri) { 397 } else { 1 };
    for length in (0..file.len()).step_by(step) {
        assert!(Tokenizer::parse(&file[..length], count).is_err());
    }
    assert!(Tokenizer::parse(&file, count - 1).is_err());
    assert!(Tokenizer::parse(&file, usize::MAX).is_err());
    // A piece that says it has 4 GB
    let mut long = file.clone();
    long[8..12].fill(0xff);
    let error = Tokenizer::parse(&long, count).err().unwrap();
    assert!(matches!(error, FileError::Length { .. }), "{error}");
}

/// Two layers, 12 tokens and room for 7
fn small(shared: bool) -> (Config, Weights) {
    let layer = 2 * 24 + 4 * 24 * 24 + 3 * 24 * 40;
    let scores = if shared { 0 } else { 12 * 24 };
    let count = 12 * 24 + 2 * layer + 24 + 7 * 4 + scores;
    let words = if shared { 12 } else { -12 };
    let header = [24, 40, 2, 6, 6, words, 7];
    let mut file = llama_file(header, count);
    let mut rng = Rng::new(5);
    for number in file[28..].as_chunks_mut::<4>().0 {
        *number = (0.5 * rng.unit()).to_le_bytes();
    }
    llama::load(&file).unwrap()
}

#[test]
fn a_story_goes_on_until_the_cache_is_full() {
    for shared in [true, false] {
        let (c, weights) = small(shared);
        let model = weights.model(&c).unwrap();
        let cpu = Cpu::detect();
        let story = model.story(cpu, &[1, 4], |s| largest(s)).unwrap();
        let tokens: Vec<usize> = story.map(Result::unwrap).collect();
        // It reads the prompt and five of its own tokens.
        assert_eq!(tokens.len(), 6);

        // The same without a cache: read everything for each token.
        let mut all = vec![1, 4];
        for &token in &tokens {
            let mut scores = Tensor::zeros(&[1, 12]).unwrap();
            let mut text = Text::new(&c).unwrap();
            model.read(cpu, &mut text, &all, &mut scores).unwrap();
            assert_eq!(largest(scores.as_slice()), token);
            all.push(token);
        }
    }
}

#[test]
fn wrong_tokens_are_errors() {
    let (c, weights) = small(true);
    let model = weights.model(&c).unwrap();
    let cpu = Cpu::detect();
    let mut story = model.story(cpu, &[1, 12], |s| largest(s)).unwrap();
    assert!(story.next().unwrap().is_err());
    assert!(story.next().is_none());
    assert!(model.story(cpu, &[], |s| largest(s)).is_err());
    assert!(model.story(cpu, &[1; 8], |s| largest(s)).is_err());
    let full = model.story(cpu, &[1; 7], |s| largest(s)).unwrap();
    assert_eq!(full.count(), 1);
}

#[test]
fn threads_change_no_bit() {
    let (c, weights) = small(true);
    let model = weights.model(&c).unwrap();
    let pool = Pool::new(3);
    let split = |&matrix| Ok(Split { matrix, pool: &pool, small: 0 });
    let split = model.map(split).unwrap();
    let cpu = Cpu::detect();
    let mut one = Tensor::zeros(&[1, 12]).unwrap();
    let mut many = Tensor::zeros(&[1, 12]).unwrap();
    let mut text = Text::new(&c).unwrap();
    model.read(cpu, &mut text, &[1, 5, 7], &mut one).unwrap();
    text.back_to(0);
    split.read(cpu, &mut text, &[1, 5, 7], &mut many).unwrap();
    // In Miri, `sin` returns other last bits for each call.
    let error = if cfg!(miri) { 1e-4 } else { 0.0 };
    for (x, y) in one.as_slice().iter().zip(many.as_slice()) {
        assert!((x - y).abs() <= error, "{x} {y}");
    }
}

/// Every kind of matrix has to give the rows and products of the first
/// one, up to `error`.
fn check(m: impl Rows, like: &Tensor<f32>, error: f32) {
    let (rows, columns) = (like.shape()[0], like.shape()[1]);
    let x = Rng::new(8).tensor(&[2, columns]).unwrap();
    let mut row = vec![0.0; columns];
    for part in [0..rows, 0..0, 2..5, rows - 1..rows] {
        let few = m.part(part.clone()).unwrap();
        assert_eq!(few.rows(), part.len());
        let mut to = Tensor::zeros(&[2, part.len()]).unwrap();
        few.times(Cpu::detect(), x.view(), to.view_mut()).unwrap();
        let mut wrong = Tensor::zeros(&[2, part.len() + 1]).unwrap();
        let result =
            few.times(Cpu::detect(), x.view(), wrong.view_mut());
        assert!(result.is_err());
        for (i, n) in part.enumerate() {
            few.copy_row(i, &mut row).unwrap();
            let exact = like.view().row(&[n]).unwrap();
            for (a, b) in row.iter().zip(exact) {
                assert!((a - b).abs() <= error, "{a} {b}");
            }
            for word in 0..2 {
                let x = x.view().row(&[word]).unwrap();
                let sum: f32 =
                    x.iter().zip(exact).map(|(x, y)| x * y).sum();
                let found = to[[word, i]];
                let bound = 3.0 * error * columns as f32 + 1e-4;
                assert!((sum - found).abs() <= bound, "{sum} {found}");
            }
        }
        assert!(few.copy_row(few.rows(), &mut row).is_err());
        assert!(few.copy_row(0, &mut row[1..]).is_err());
        assert!(few.part(0..few.rows() + 1).is_err());
    }
}

#[test]
fn all_kinds_of_matrices() {
    let like = Rng::new(9).tensor(&[9, 33]).unwrap();
    let small = Quantized::new(like.view()).unwrap();
    let pool = Pool::new(2);
    check(like.view(), &like, 0.0);
    check(small.view(), &like, 0.5 / 127.0 + 1e-6);
    let matrix = small.view();
    check(
        Split { matrix, pool: &pool, small: 0 },
        &like,
        0.5 / 127.0 + 1e-6,
    );
}
