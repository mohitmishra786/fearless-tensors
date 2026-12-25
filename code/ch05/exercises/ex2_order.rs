//! Exercise 2. Somebody removed the bounds checks from this function, and
//! the comment about safety is wrong. Repair both.
//!
//! Fails with: unsafe precondition(s) violated

/// Is no element smaller than the one before it?
pub fn in_order(x: &[u32]) -> bool {
    for i in 0..x.len() {
        // SAFETY: i is less than the length.
        let (a, b) =
            unsafe { (x.get_unchecked(i), x.get_unchecked(i + 1)) };
        if a > b {
            return false;
        }
    }
    true
}
