//! Exercise 1. At most four numbers. Added from the first to the last in
//! `f32` they give 0, and their exact sum is at least 1.
//!
//! Near 100 million, neighbouring floats are 8 apart. Adding 3 is less
//! than half a step, so the sum does not move, and the 3 is lost. Then
//! -100 million takes the sum to 0. The relative error is 100 percent.
//!
//! The bound allows it: the sizes add up to 200 million, and two
//! additions may be wrong by about 2 * 6e-8 of that, which is 24.
//!
//! With 1.0 and -1.0 in place of the large numbers nothing is lost,
//! because 1 + 3 is exact.

pub fn lost() -> Vec<f32> {
    vec![1e8, 3.0, -1e8]
}
