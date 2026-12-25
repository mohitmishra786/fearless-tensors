//! Exercise 2. Somebody removed the bounds checks from this function, and
//! the comment about safety is wrong. Repair both.
//!
//! The loop reads x[i + 1], so i + 1 has to be less than the length. The
//! last i of the starter breaks this. The obvious repair, a loop up to
//! `x.len() - 1`, is worse: for an empty slice the subtraction wraps
//! around in a release build, and the loop runs through all of memory.
//! Counting from 1 needs no subtraction that can fail.
//!
//! The standard library has `is_sorted`, which is safe and does the same.
//! The best repair of all is to delete this function.

/// Is no element smaller than the one before it?
pub fn in_order(x: &[u32]) -> bool {
    for i in 1..x.len() {
        // SAFETY: 1 <= i < x.len(), so i - 1 and i are both inside.
        let (a, b) =
            unsafe { (x.get_unchecked(i - 1), x.get_unchecked(i)) };
        if a > b {
            return false;
        }
    }
    true
}
