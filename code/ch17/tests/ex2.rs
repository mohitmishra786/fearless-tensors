#[cfg_attr(feature = "starter", path = "../exercises/ex2_owner.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex2_owner.rs"
)]
mod answer;

use answer::Foreign;
use std::panic::catch_unwind;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// The calls of `give_back`
static CALLS: AtomicUsize = AtomicUsize::new(0);

/// A library in C would have this function.
unsafe extern "C" fn give_back(start: *mut f32, count: usize) {
    CALLS.fetch_add(1, Relaxed);
    let all = std::ptr::slice_from_raw_parts_mut(start, count);
    // SAFETY: `lend` has made it, with the same length.
    drop(unsafe { Box::from_raw(all) });
}

fn lend(numbers: &[f32]) -> Foreign {
    let count = numbers.len();
    let start = Box::into_raw(Box::<[f32]>::from(numbers)).cast();
    // SAFETY: the box is ours until `give_back` runs.
    unsafe { Foreign::new(start, count, give_back) }.unwrap()
}

#[test]
fn every_path_gives_it_back_once() {
    let numbers = lend(&[1.0, 2.0, 3.0]);
    assert_eq!(numbers.as_slice(), [1.0, 2.0, 3.0]);
    assert_eq!(CALLS.load(Relaxed), 0, "too early");
    drop(numbers);
    assert_eq!(CALLS.load(Relaxed), 1, "the owner is still waiting");

    let result = catch_unwind(|| {
        let numbers = lend(&[4.0]);
        numbers.as_slice()[1]
    });
    assert!(result.is_err());
    assert_eq!(CALLS.load(Relaxed), 2, "forgotten after a panic");
}

#[test]
fn null_is_no_memory() {
    // SAFETY: a null pointer is refused.
    let none =
        unsafe { Foreign::new(std::ptr::null_mut(), 3, give_back) };
    assert!(none.is_none());
}
