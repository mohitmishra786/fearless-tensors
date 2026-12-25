//! Exercise 4. Make a failing list as short as possible.
//!
//! Fails with: something can still be removed

/// Remove numbers from `list` as long as the rest still fails.
pub fn shrink_list(
    mut list: Vec<u32>,
    fails: impl Fn(&[u32]) -> bool,
) -> Vec<u32> {
    while !list.is_empty() && fails(&list[..list.len() - 1]) {
        list.pop();
    }
    list
}
