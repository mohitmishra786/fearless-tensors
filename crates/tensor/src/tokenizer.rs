//! Text to tokens and back, with the vocabulary of `llama2.c`.
#![forbid(unsafe_code)]

use crate::FileError;
use std::collections::HashMap;

/// The token in front of every text. A model that writes it has reached
/// the end of its story.
pub const BEGIN: usize = 1;

/// Tokens 3 to 258 stand for single bytes.
const BYTES: usize = 3;

// ANCHOR: type
/// The pieces of text that a model knows. A token is the number of a
/// piece.
pub struct Tokenizer {
    pieces: Vec<Vec<u8>>,
    scores: Vec<f32>,
    find: HashMap<Vec<u8>, usize>,
}
// ANCHOR_END: type

/// The first `N` bytes of `rest`, which then begins after them
fn take<const N: usize>(
    rest: &mut &[u8],
) -> Result<[u8; N], FileError> {
    let short = FileError::Length { needed: N, found: rest.len() };
    let (first, others) = rest.split_first_chunk::<N>().ok_or(short)?;
    *rest = others;
    Ok(*first)
}

impl Tokenizer {
    // ANCHOR: parse
    /// Read a file with `count` pieces. Each one is stored as a score,
    /// a length and its bytes.
    pub fn parse(
        file: &[u8],
        count: usize,
    ) -> Result<Tokenizer, FileError> {
        let mut rest = file;
        let _longest: [u8; 4] = take(&mut rest)?;
        let (mut pieces, mut scores) = (Vec::new(), Vec::new());
        for _ in 0..count {
            scores.push(f32::from_le_bytes(take(&mut rest)?));
            let length = u32::from_le_bytes(take(&mut rest)?) as usize;
            let found = rest.len();
            let short = FileError::Length { needed: length, found };
            let (piece, others) =
                rest.split_at_checked(length).ok_or(short)?;
            pieces.push(piece.to_vec());
            rest = others;
        }
        if !rest.is_empty() {
            let (needed, found) = (file.len() - rest.len(), file.len());
            return Err(FileError::Length { needed, found });
        }
        let both = pieces.iter().cloned().zip(0..);
        let find = both.collect();
        Ok(Tokenizer { pieces, scores, find })
    }
    // ANCHOR_END: parse

    // ANCHOR: letters
    /// `BEGIN`, a space, and a token for each letter. A letter that has
    /// none becomes one token for each of its bytes.
    fn letters(&self, text: &str) -> Vec<usize> {
        let mut tokens = vec![BEGIN];
        if !text.is_empty() {
            tokens.extend(self.find.get(&b" "[..]));
        }
        for letter in text.chars() {
            let mut buffer = [0; 4];
            let bytes = letter.encode_utf8(&mut buffer).as_bytes();
            match self.find.get(bytes) {
                Some(&token) => tokens.push(token),
                None => {
                    let bytes = bytes.iter().map(|&b| usize::from(b));
                    tokens.extend(bytes.map(|b| b + BYTES));
                }
            }
        }
        tokens
    }
    // ANCHOR_END: letters

    // ANCHOR: encode
    /// The tokens after each step. A step joins two neighbours.
    pub fn steps(
        &self,
        text: &str,
    ) -> impl Iterator<Item = Vec<usize>> + use<'_> {
        std::iter::successors(Some(self.letters(text)), |tokens| {
            let (at, token) = self.best_pair(tokens)?;
            let mut tokens = tokens.clone();
            tokens[at] = token;
            tokens.remove(at + 1);
            Some(tokens)
        })
    }

    /// The tokens of a text, with `BEGIN` in front
    pub fn encode(&self, text: &str) -> Vec<usize> {
        self.steps(text).last().unwrap_or_default()
    }
    // ANCHOR_END: encode

    // ANCHOR: pair
    /// The two neighbours whose joined text has the largest score, and
    /// the token for it. Of equal scores, the first one counts.
    fn best_pair(&self, tokens: &[usize]) -> Option<(usize, usize)> {
        let mut best = None;
        let mut largest = f32::NEG_INFINITY;
        for (at, pair) in tokens.array_windows::<2>().enumerate() {
            let both: Vec<u8> = pair
                .iter()
                .filter_map(|&token| self.pieces.get(token))
                .flatten()
                .copied()
                .collect();
            if let Some(&token) = self.find.get(&both)
                && self.scores[token] > largest
            {
                largest = self.scores[token];
                best = Some((at, token));
            }
        }
        best
    }
    // ANCHOR_END: pair

    // ANCHOR: decode
    /// Add the bytes of a token to `text`. The token in front of it is
    /// `before`. The text may end in the middle of a letter.
    pub fn decode(
        &self,
        before: usize,
        token: usize,
        text: &mut Vec<u8>,
    ) {
        let byte = token.checked_sub(BYTES).map(u8::try_from);
        if let Some(Ok(byte)) = byte {
            return text.push(byte);
        }
        let Some(piece) = self.pieces.get(token) else { return };
        // The first word of a text has no space in front of it.
        let skip = before == BEGIN && piece.starts_with(b" ");
        text.extend_from_slice(&piece[usize::from(skip)..]);
    }
    // ANCHOR_END: decode

    /// The text of some tokens. The first one is a `BEGIN` and has no
    /// text. Bytes that are no letter become the sign U+FFFD.
    pub fn text(&self, tokens: &[usize]) -> String {
        let mut text = Vec::new();
        for pair in tokens.array_windows::<2>() {
            self.decode(pair[0], pair[1], &mut text);
        }
        String::from_utf8_lossy(&text).into_owned()
    }
}
