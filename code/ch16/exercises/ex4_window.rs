//! Exercise 4. A prompt that is too long.
//!
//! A model has room for `positions` tokens, and we want at least `new`
//! new ones. If the prompt is too long, something has to go. Keep the
//! first token, which is always `BEGIN`, and the end of the text. The
//! model needs to know where it is, and what was said last.
//!
//! The story reads all tokens but the last one that it writes.
//!
//! Fails with: the wrong tokens

/// The part of a prompt that leaves room for `new` tokens. `None` if
/// there cannot be room for them.
pub fn fit(
    prompt: &[usize],
    positions: usize,
    new: usize,
) -> Option<Vec<usize>> {
    let room = positions - new;
    Some(prompt.iter().copied().take(room).collect())
}
