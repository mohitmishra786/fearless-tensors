//! Exercise 2. Four functions with `unsafe` inside.
//!
//! The unsound one is `pair`. With i == j it returns two exclusive
//! references to one element, and safe code can make this call. Being
//! inside is not enough for `&mut`. The elements also have to differ.
//!
//! A common wrong answer is `tail`, because the result overlaps with
//! `data`. But the result borrows `data`, so the caller cannot use both
//! at once. `even` hands out many references at once, and it may: they
//! are shared, and nobody can write while they live. `ends` would have
//! the same bug as `pair` without its test for two elements.
//!
//! The standard library has `get_disjoint_mut` for this task.

/// The first and the last element, if there are two.
pub fn ends(data: &mut [i32]) -> Option<(&mut i32, &mut i32)> {
    let (first, len) = (data.as_mut_ptr(), data.len());
    if len < 2 {
        return None;
    }
    // SAFETY: 0 and len - 1 are inside, and different.
    Some(unsafe { (&mut *first, &mut *first.add(len - 1)) })
}

/// The elements at positions `i` and `j`.
pub fn pair(
    data: &mut [i32],
    i: usize,
    j: usize,
) -> Option<(&mut i32, &mut i32)> {
    let (first, len) = (data.as_mut_ptr(), data.len());
    if i >= len || j >= len || i == j {
        return None;
    }
    // SAFETY: i and j are inside, and different.
    Some(unsafe { (&mut *first.add(i), &mut *first.add(j)) })
}

/// Every second element, for reading.
pub fn even(data: &[i32]) -> Vec<&i32> {
    let first = data.as_ptr();
    // SAFETY: 2 * n is less than the length for these n. Shared
    // references may lead to the same elements as `data`.
    (0..data.len().div_ceil(2))
        .map(|n| unsafe { &*first.add(2 * n) })
        .collect()
}

/// The data without the first `skip` elements.
pub fn tail(data: &mut [i32], skip: usize) -> &mut [i32] {
    let skip = skip.min(data.len());
    let (first, len) = (data.as_mut_ptr(), data.len());
    // SAFETY: skip is at most len, so the slice ends where the data
    // ends. `data` itself is not used while the result lives.
    unsafe {
        std::slice::from_raw_parts_mut(first.add(skip), len - skip)
    }
}
