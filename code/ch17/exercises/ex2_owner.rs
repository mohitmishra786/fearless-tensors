//! Exercise 2. The memory of somebody else.
//!
//! A library in C gives us numbers, and a function that takes them
//! back. `Foreign` lets us read them like a slice. When it is dropped,
//! the memory has to go back to its owner, exactly once, and with the
//! function of the owner.
//!
//! This version never gives anything back.
//!
//! Fails with: the owner is still waiting

use std::ptr::NonNull;

/// The function that takes the numbers back
pub type Free = unsafe extern "C" fn(*mut f32, usize);

/// Numbers that belong to a library in C
pub struct Foreign {
    start: NonNull<f32>,
    count: usize,
    #[allow(dead_code)]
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
