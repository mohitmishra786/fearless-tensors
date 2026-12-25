//! Exercise 4. Who gives it back?
//!
//! The word is `Clone`. A copy of the handle is not a copy of the
//! workspace, but both think that they own it. Without `Clone` there is
//! one owner, and `drop` runs once. Two jobs can borrow the same value.
//!
//! The proof in `drop` was incomplete, too. It is not enough that the
//! number comes from `make`. It must not have been freed before.

use std::ffi::c_int;

/// The functions of the library
#[derive(Clone, Copy)]
pub struct Library {
    make: unsafe extern "C" fn() -> c_int,
    free: unsafe extern "C" fn(c_int),
}

impl Library {
    /// # Safety
    ///
    /// `make` can be called at any time, and `free` with each number
    /// that comes from `make`, once.
    pub unsafe fn new(
        make: unsafe extern "C" fn() -> c_int,
        free: unsafe extern "C" fn(c_int),
    ) -> Library {
        Library { make, free }
    }
}

pub struct Workspace {
    library: Library,
    number: c_int,
}

impl Workspace {
    pub fn new(library: Library) -> Workspace {
        // SAFETY: `Library::new` promises that this is allowed.
        let number = unsafe { (library.make)() };
        Workspace { library, number }
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        // SAFETY: the number comes from `make`. There is no second handle
        // with it, and this one ends here.
        unsafe { (self.library.free)(self.number) }
    }
}

/// Use a workspace for two jobs, one after the other.
pub fn two_jobs(library: Library, job: impl Fn(&Workspace)) {
    let work = Workspace::new(library);
    job(&work);
    job(&work);
}
