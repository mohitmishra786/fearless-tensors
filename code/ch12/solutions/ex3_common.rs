//! The shapes are compared from the right. A dimension that is missing
//! counts as 1. Two sizes agree if they are equal or if one of them is
//! 1, and then the other one is the result.
//!
//! A common wrong answer takes the maximum of the two sizes. That is
//! wrong for 0: with 1 and 0 the common size is 0, since one element
//! can be repeated zero times. Another one compares from the left.

pub fn common(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let dims = a.len().max(b.len());
    let size = |shape: &[usize], d: usize| {
        let missing = dims - shape.len();
        d.checked_sub(missing).map_or(1, |d| shape[d])
    };
    let both = (0..dims).map(|d| (size(a, d), size(b, d)));
    both.map(|sizes| match sizes {
        (1, size) | (size, 1) => Some(size),
        (a, b) => (a == b).then_some(a),
    })
    .collect()
}
