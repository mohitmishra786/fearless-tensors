//! Exercise 3. A sum whose error grows with the logarithm of its length.
//!
//! Fails with: larger than the bound for pairs

pub fn sum_in_pairs(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |sum, x| sum + x)
}
