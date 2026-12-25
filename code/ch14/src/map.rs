//! A file as a slice, without reading it first.
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::ptr::{NonNull, null_mut};

// ANCHOR: declare
unsafe extern "C" {
    unsafe fn mmap(
        address: *mut c_void,
        length: usize,
        protection: c_int,
        flags: c_int,
        file: c_int,
        offset: i64,
    ) -> *mut c_void;
    unsafe fn munmap(address: *mut c_void, length: usize) -> c_int;
}

/// `PROT_READ` and `MAP_PRIVATE`, the same on Linux and macOS
const READ: c_int = 1;
const PRIVATE: c_int = 2;
// ANCHOR_END: declare

// ANCHOR: map
/// The bytes of a file. The system reads a page when it is touched.
pub struct Mapped {
    start: NonNull<u8>,
    length: usize,
}

impl Mapped {
    /// # Safety
    ///
    /// Nobody changes or cuts the file as long as the value lives. This
    /// includes all other programs.
    pub unsafe fn new(file: &File) -> io::Result<Mapped> {
        let length = file.metadata()?.len();
        let length =
            usize::try_from(length).map_err(io::Error::other)?;
        let fd = file.as_raw_fd();
        // SAFETY: with a null address the system chooses a free place,
        // so no memory of ours is replaced.
        let start =
            unsafe { mmap(null_mut(), length, READ, PRIVATE, fd, 0) };
        // An error is -1 and not null.
        if start.addr() == usize::MAX {
            return Err(io::Error::last_os_error());
        }
        let start = NonNull::new(start.cast()).expect("a free place");
        Ok(Mapped { start, length })
    }
    // ANCHOR_END: map

    // ANCHOR: bytes
    /// All bytes of the file
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the map has this length, and `drop` ends it. By the
        // promise of `new` nobody writes to it.
        unsafe {
            std::slice::from_raw_parts(self.start.as_ptr(), self.length)
        }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: both values are from `mmap`, and no slice is left.
        unsafe { munmap(self.start.as_ptr().cast(), self.length) };
    }
}
// ANCHOR_END: bytes

// ANCHOR: floats
/// The same bytes as numbers, if they start at a multiple of 4 and the
/// processor stores the lowest byte first
pub fn as_floats(bytes: &[u8]) -> Option<&[f32]> {
    // SAFETY: every four bytes are a valid f32.
    let (before, numbers, after) = unsafe { bytes.align_to::<f32>() };
    let whole = before.is_empty() && after.is_empty();
    (whole && cfg!(target_endian = "little")).then_some(numbers)
}
// ANCHOR_END: floats
