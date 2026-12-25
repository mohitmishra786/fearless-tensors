//! Exercise 2, solved. `drop` calls the function of the owner. Rust
//! runs it once for each value: at the end of the scope, after an early
//! return, and after a panic. That is what a C program has to do by
//! hand on every path.
//!
//! `Vec::from_raw_parts` would compile, and its `drop` would give the
//! memory to the allocator of Rust. This allocator has never seen it.
//! The behaviour is undefined, also if both are `malloc` below.
//!
//! `Foreign` has a pointer inside, so it is not `Send`. This is right.
//! Nobody has promised that `free` may run in another thread.

use std::ptr::NonNull;

/// The function that takes the numbers back
pub type Free = unsafe extern "C" fn(*mut f32, usize);

/// Numbers that belong to a library in C
pub struct Foreign {
    start: NonNull<f32>,
    count: usize,
    free: Free,
}

impl Foreign {
    /// Take over some numbers. `None` if the pointer is null.
    ///
    /// # Safety
    ///
    /// `count` numbers are at `start`. Nobody else uses them until
    /// `free` is called with the same two values, and that is allowed
    /// from this thread.
    pub unsafe fn new(
        start: *mut f32,
        count: usize,
        free: Free,
    ) -> Option<Foreign> {
        Some(Foreign { start: NonNull::new(start)?, count, free })
    }

    /// The numbers
    pub fn as_slice(&self) -> &[f32] {
        // SAFETY: the caller of `new` has promised it.
        unsafe {
            std::slice::from_raw_parts(self.start.as_ptr(), self.count)
        }
    }
}

impl Drop for Foreign {
    fn drop(&mut self) {
        // SAFETY: these are the values from `new`, and this runs once.
        unsafe { (self.free)(self.start.as_ptr(), self.count) }
    }
}
