//! Exercise 2, solved. In the order of their starts, a tensor can only
//! begin inside of an earlier one if it begins before the largest end
//! so far. The end of the last neighbour is not enough: a long tensor
//! can contain two short ones. Empty tensors are left out.
//!
//! To compare all pairs is right, too. But a file with 100,000 tensors
//! would then need five billion comparisons, and the file decides how
//! many there are.

/// If any two tensors have a byte in common
pub fn overlap(places: &[(usize, usize)]) -> bool {
    let full = places.iter().filter(|(start, end)| start < end);
    let mut places: Vec<_> = full.collect();
    places.sort();
    let mut last = 0;
    for &(start, end) in places {
        if start < last {
            return true;
        }
        last = last.max(end);
    }
    false
}
