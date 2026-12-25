//! Divide all numbers by the largest one. Then each square is at most
//! 1, and the sum is at most the number of elements. The result is
//! multiplied by the same number at the end.
//!
//! A common wrong answer forgets the case in which all numbers are 0.
//! Then the largest is 0 as well, and 0 / 0 is not a number. It also
//! multiplies by 1 / largest instead of dividing. For a very small
//! number this 1 / largest is infinite.
//!
//! The library does not do this. The activations of a trained model are
//! far away from 1e19, and the maximum would need another walk through
//! the numbers.

pub fn root_mean_square(x: &[f32]) -> f32 {
    let largest = x.iter().fold(0.0_f32, |max, x| max.max(x.abs()));
    if largest == 0.0 {
        return 0.0;
    }
    let parts = x.iter().map(|x| x / largest);
    let sum: f32 = parts.map(|x| x * x).sum();
    (sum / x.len() as f32).sqrt() * largest
}
