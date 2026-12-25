#[cfg_attr(feature = "starter", path = "../exercises/ex4_handle.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_handle.rs"
)]
mod answer;

use answer::{Library, two_jobs};
use std::cell::Cell;
use std::ffi::c_int;

thread_local! {
    static MADE: Cell<c_int> = const { Cell::new(0) };
    static FREED: Cell<c_int> = const { Cell::new(0) };
}

unsafe extern "C" fn make() -> c_int {
    MADE.set(MADE.get() + 1);
    MADE.get()
}

unsafe extern "C" fn free(_: c_int) {
    FREED.set(FREED.get() + 1);
}

#[test]
fn freed_once() {
    let jobs = Cell::new(0);
    // SAFETY: both only count.
    let library = unsafe { Library::new(make, free) };
    two_jobs(library, |_| {
        assert_eq!(FREED.get(), 0, "used after it was freed");
        jobs.set(jobs.get() + 1);
    });
    assert_eq!(jobs.get(), 2);
    assert_eq!(
        MADE.get(),
        FREED.get(),
        "every workspace has to be freed once"
    );
}
