//! Above 88.73, e^x is infinity. The sum is infinite, too, and infinity
//! divided by itself is not a number.
//!
//! Below -103.98, e^x is less than half of the smallest `f32` and
//! becomes 0. If this happens to all scores, their sum is 0, and 0 / 0
//! is not a number either. One larger score is enough to repair it, and
//! this is why the library subtracts the largest one: then the largest
//! e^x is 1.
//!
//! A common wrong answer for the second case is -100. That gives a
//! number close to 0, but not 0.

/// Scores for which some e^x does not fit into an `f32`
pub fn too_large() -> Vec<f32> {
    vec![1.0, 2.0, 100.0]
}

/// Scores for which every e^x is 0
pub fn too_small() -> Vec<f32> {
    vec![-200.0, -201.0, -202.0]
}
