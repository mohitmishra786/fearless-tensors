//! Exercise 4, solved. The last token that is written is never read, so
//! `new` tokens need `new - 1` places. `checked_sub` answers the
//! question what happens if somebody wants more tokens than the model
//! has places. In the starter that is an overflow: a panic in a debug
//! build, and a huge number in a release build.
//!
//! There has to be room for `BEGIN` and one more token, or for a prompt
//! that is shorter than that. Without the first token the model would
//! start in the middle of nowhere. It has never seen that in its
//! training.

/// The part of a prompt that leaves room for `new` tokens. `None` if
/// there cannot be room for them.
pub fn fit(
    prompt: &[usize],
    positions: usize,
    new: usize,
) -> Option<Vec<usize>> {
    let room = positions.checked_sub(new.saturating_sub(1))?;
    if prompt.len() <= room {
        return Some(prompt.to_vec());
    }
    let (first, rest) = prompt.split_first()?;
    let end = room.checked_sub(1).filter(|&end| end > 0)?;
    let mut kept = vec![*first];
    kept.extend_from_slice(&rest[rest.len() - end..]);
    Some(kept)
}
