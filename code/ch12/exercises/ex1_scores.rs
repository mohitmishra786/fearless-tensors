//! Exercise 1. Scores that break the formula.
//!
//! `softmax_naive` calculates e^x for each score and divides by the
//! sum. Find two lists of finite scores for which the result contains a
//! NaN, one for each reason below. The softmax of the library has no
//! problem with them.
//!
//! Fails with: the simple softmax has no problem with

/// Scores for which some e^x does not fit into an `f32`
pub fn too_large() -> Vec<f32> {
    vec![1.0, 2.0, 3.0]
}

/// Scores for which every e^x is 0
pub fn too_small() -> Vec<f32> {
    vec![-1.0, -2.0, -3.0]
}
