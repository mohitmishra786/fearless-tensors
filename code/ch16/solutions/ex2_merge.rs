//! Exercise 2, solved. All pairs are looked at before one is joined.
//! The comparison is `>` and not `>=`, so the first of two equal
//! scores stays.
//!
//! Longer pieces are not always better. "low" + "er" and "lo" + "wer"
//! have the same letters, and only one of them is what the model has
//! seen in its training. With the other pieces it still writes
//! something. The text is only worse, and no test of the model finds
//! the reason. That is why a tokenizer needs tests of its own.

/// Join the pieces of a text. The vocabulary has a score for each.
pub fn join(text: &str, vocabulary: &[(&str, f32)]) -> Vec<String> {
    let mut pieces: Vec<String> =
        text.chars().map(String::from).collect();
    let known = |piece: &str| {
        vocabulary.iter().find(|(p, _)| *p == piece).map(|(_, s)| *s)
    };
    loop {
        let both = |i: usize| format!("{}{}", pieces[i], pieces[i + 1]);
        let mut best: Option<(usize, f32)> = None;
        for i in 0..pieces.len().saturating_sub(1) {
            if let Some(score) = known(&both(i))
                && best.is_none_or(|(_, largest)| score > largest)
            {
                best = Some((i, score));
            }
        }
        let Some((i, _)) = best else { return pieces };
        pieces[i] = both(i);
        pieces.remove(i + 1);
    }
}
