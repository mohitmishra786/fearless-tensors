//! Exercise 2. Four functions with `unsafe` inside. Three are sound for
//! all arguments. Find the fourth and repair it.
//!
//! Fails with: two references to one element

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
    if i >= len || j >= len {
        return None;
    }
    // SAFETY: i and j are inside.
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
