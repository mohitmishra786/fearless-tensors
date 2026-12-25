//! Exercise 4. Who gives it back?
//!
//! A C library makes a workspace with `make`, and each one has to go to
//! `free` exactly once. This wrapper compiles, and it frees a workspace
//! as often as somebody made a copy of the handle. Find the word that
//! allows it, and give back the workspace when the owner is gone.
//!
//! Fails with: used after it was freed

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

#[derive(Clone)]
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
        // SAFETY: the number comes from `make`.
        unsafe { (self.library.free)(self.number) }
    }
}

/// Use a workspace for two jobs, one after the other.
pub fn two_jobs(library: Library, job: impl Fn(&Workspace)) {
    let work = Workspace::new(library);
    let again = work.clone();
    job(&work);
    drop(work);
    job(&again);
}
