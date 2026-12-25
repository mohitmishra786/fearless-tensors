//! Exercise 2. The better pair.
//!
//! A tokenizer joins two neighbours again and again until no pair is in
//! the vocabulary. This one takes the first pair that it finds. The
//! model has learned from texts in which the pair with the largest
//! score was joined first. Of equal scores, the first pair counts.
//!
//! Fails with: the wrong pieces

/// Join the pieces of a text. The vocabulary has a score for each.
pub fn join(text: &str, vocabulary: &[(&str, f32)]) -> Vec<String> {
    let mut pieces: Vec<String> =
        text.chars().map(String::from).collect();
    let known = |piece: &str| {
        vocabulary.iter().find(|(p, _)| *p == piece).map(|(_, s)| *s)
    };
    loop {
        let both = |i: usize| format!("{}{}", pieces[i], pieces[i + 1]);
        let pairs = 0..pieces.len().saturating_sub(1);
        let found = pairs.clone().find(|&i| known(&both(i)).is_some());
        let Some(i) = found else { return pieces };
        pieces[i] = both(i);
        pieces.remove(i + 1);
    }
}
