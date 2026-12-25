//! Exercise 4. Make a failing list as short as possible.
//!
//! Try to remove each number. When the list without it still fails, keep
//! the shorter list and look at the same place again, where the next
//! number is now. After a success, a number that was needed before may
//! have become useless, so the whole pass runs again until nothing can
//! be removed.
//!
//! The starter only takes from the end. It stops at the last number
//! that matters, and everything in front stays.

/// Remove numbers from `list` as long as the rest still fails.
pub fn shrink_list(
    mut list: Vec<u32>,
    fails: impl Fn(&[u32]) -> bool,
) -> Vec<u32> {
    loop {
        let before = list.len();
        let mut n = 0;
        while n < list.len() {
            let mut shorter = list.clone();
            shorter.remove(n);
            if fails(&shorter) {
                list = shorter;
            } else {
                n += 1;
            }
        }
        if list.len() == before {
            return list;
        }
    }
}
