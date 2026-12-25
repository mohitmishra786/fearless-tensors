//! Exercise 3. The common shape.
//!
//! `zip_with` broadcasts `a` and `b` to the shape of `c`, and the
//! caller has to know this shape. Calculate the smallest shape that
//! both of them can be broadcast to, or `None` if there is none.
//!
//! Fails with: the shape for [3, 1] and [4]

pub fn common(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let larger = if a.len() >= b.len() { a } else { b };
    Some(larger.to_vec())
}
