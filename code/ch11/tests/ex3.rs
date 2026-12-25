#[cfg_attr(feature = "starter", path = "../exercises/ex3_hole.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex3_hole.rs")]
mod answer;

use answer::sums;
use std::cell::Cell;
use std::ffi::c_int;

thread_local! {
    static CALL: Cell<Option<(c_int, c_int)>> = const { Cell::new(None) };
}

/// Notes the call and touches nothing, so that a hole does no harm here.
unsafe extern "C" fn note(
    _: *const f32,
    rows: c_int,
    columns: c_int,
    _: *mut f32,
) {
    CALL.set(Some((rows, columns)));
}

/// The sizes that C got, if it was called
fn call(
    x: &[f32],
    shape: [usize; 2],
    out: &mut [f32],
) -> Option<(c_int, c_int)> {
    CALL.set(None);
    // SAFETY: `note` touches no element at all.
    let result = unsafe { sums(note, x, shape, out) };
    assert_eq!(result.is_some(), CALL.get().is_some());
    CALL.get()
}

#[test]
fn right_sizes_go_through() {
    assert_eq!(call(&[1.0; 6], [2, 3], &mut [0.0; 2]), Some((2, 3)));
    assert_eq!(call(&[], [0, 3], &mut []), Some((0, 3)));
}

#[test]
fn wrong_sizes_do_not() {
    let hole = "C would leave the slices";
    assert_eq!(call(&[1.0; 5], [2, 3], &mut [0.0; 2]), None, "{hole}");
    assert_eq!(call(&[1.0; 6], [2, 3], &mut [0.0; 1]), None, "{hole}");
    #[cfg(target_pointer_width = "64")]
    for rows in [1 << 31, (1 << 32) + 1] {
        assert_eq!(call(&[], [rows, 0], &mut [0.0; 1]), None, "{hole}");
    }
}
