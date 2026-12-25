//! Exercise 2. Two tensors, one byte.
//!
//! Each pair is where a tensor starts and where it ends. Two tensors
//! must not share a byte. The pairs come in any order, and a tensor
//! without elements has a start and an end that are equal. It shares
//! nothing with anybody. This function only looks at neighbours in the
//! list.
//!
//! Fails with: nobody noticed

/// If any two tensors have a byte in common
pub fn overlap(places: &[(usize, usize)]) -> bool {
    places.windows(2).any(|pair| pair[1].0 < pair[0].1)
}
