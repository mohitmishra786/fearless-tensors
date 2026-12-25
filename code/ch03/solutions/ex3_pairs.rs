//! Exercise 3. A sum whose error grows with the logarithm of its length.
//!
//! Cut the slice in two halves, add each one, and add the two results.
//! A number then passes through one addition for each time that its
//! slice was cut. A slice of 100,000 numbers is cut 17 times, so there
//! are 17 roundings where the simple loop has 99,999.
//!
//! A common wrong answer adds neighbours, (x0 + x1) + (x2 + x3) + ...,
//! and then adds these small sums in a simple loop. That halves the
//! number of roundings and no more.

pub fn sum_in_pairs(x: &[f32]) -> f32 {
    match x {
        [] => 0.0,
        [x] => *x,
        _ => {
            let (left, right) = x.split_at(x.len() / 2);
            sum_in_pairs(left) + sum_in_pairs(right)
        }
    }
}
