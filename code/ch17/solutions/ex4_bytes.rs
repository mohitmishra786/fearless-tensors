//! Exercise 4, solved. `checked_rem` is `None` for a size of 0, and for
//! the one division that overflows. Otherwise the remainder has to be
//! 0. An iterator over `Option` can be collected into an `Option` of a
//! `Vec`, and the first `None` ends it.
//!
//! With the starter, a stride of 6 bytes becomes 1 element. The view
//! would have the right shape, it would stay inside of the buffer, and
//! every number but the first would be wrong.

/// Strides in elements, if there are any
pub fn in_elements(
    strides: &[isize],
    size: usize,
) -> Option<Vec<isize>> {
    let size = isize::try_from(size).ok()?;
    let whole = |&stride: &isize| {
        let rest = stride.checked_rem(size)?;
        (rest == 0).then(|| stride / size)
    };
    strides.iter().map(whole).collect()
}
