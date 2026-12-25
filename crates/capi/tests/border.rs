//! The C interface, called as a program in C would do it.
use fearless::{
    fl_error, fl_matmul, fl_model_free, fl_model_new, fl_text_free,
    fl_version, fl_write,
};
use std::ffi::{CStr, CString};
use std::ptr::{null, null_mut};
use tensor::testing::{Rng, llama_file};

/// What `fl_error` says
fn error() -> String {
    // SAFETY: the text stays until the next call in this thread.
    let text = unsafe { CStr::from_ptr(fl_error()) };
    text.to_str().unwrap().to_string()
}

#[test]
fn a_product() {
    assert_eq!(fl_version(), 1);
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let mut to = [100.0_f32; 4];
    let start = to.as_mut_ptr();
    // SAFETY: the arrays have these sizes.
    let result =
        unsafe { fl_matmul(a.as_ptr(), b.as_ptr(), start, 2, 3, 2) };
    assert_eq!(result, 1);
    assert_eq!(to, [104.0, 105.0, 110.0, 111.0]);
}

#[test]
fn wrong_arguments() {
    let a = [1.0_f32; 4];
    let mut to = [0.0_f32; 8];
    let (x, start) = (a.as_ptr(), to.as_mut_ptr());
    let odd = x.wrapping_byte_add(1);
    let middle = start.wrapping_add(2);
    let large = 1 << 40;
    let cases = [
        (null(), x, start, 2, "a pointer is null"),
        (x, x, null_mut(), 2, "a pointer is null"),
        (odd, x, start, 2, "a pointer is not aligned"),
        (x, x, start, large, "a buffer is too large"),
        (
            start.cast_const(),
            x,
            start,
            2,
            "the result overlaps with an argument",
        ),
        (
            x,
            start.cast_const(),
            middle,
            2,
            "the result overlaps with an argument",
        ),
    ];
    for (a, b, to, n, message) in cases {
        // SAFETY: the arrays are large enough for 2, and all others are
        // refused before anything is read.
        let result = unsafe { fl_matmul(a, b, to, n, n, n) };
        assert_eq!(result, 0);
        assert_eq!(error(), message);
    }
    assert_eq!(to, [0.0; 8]);
}

/// The two files of a tiny model with random weights
fn files() -> (Vec<u8>, Vec<u8>) {
    let words = 259 + 26;
    let layer = 2 * 8 + 4 * 8 * 8 + 3 * 8 * 16;
    let count = words * 8 + layer + 8 + 16 * 4;
    let header = [8, 16, 1, 2, 2, words as i32, 16];
    let mut weights = llama_file(header, count);
    let mut rng = Rng::new(3);
    for number in weights[28..].as_chunks_mut::<4>().0 {
        *number = rng.unit().to_le_bytes();
    }
    let mut vocabulary = 1_i32.to_le_bytes().to_vec();
    for n in 0..words {
        let letter = match n.checked_sub(259) {
            Some(n) => b'a' + n as u8,
            None => 0,
        };
        vocabulary.extend(0.0_f32.to_le_bytes());
        vocabulary.extend(1_i32.to_le_bytes());
        vocabulary.push(letter);
    }
    (weights, vocabulary)
}

#[test]
fn a_story() {
    let (weights, words) = files();
    let (w, n) = (weights.as_ptr(), weights.len());
    // SAFETY: the pointers come with their sizes. Each value goes back
    // once, and the texts go back after the model, which is allowed.
    unsafe {
        let model = fl_model_new(w, n, words.as_ptr(), words.len());
        assert!(!model.is_null(), "{}", error());
        let first = fl_write(model, c"abc".as_ptr(), 5);
        let again = fl_write(model, c"abc".as_ptr(), 5);
        assert!(!first.is_null(), "{}", error());
        let long = CString::new("a".repeat(100)).unwrap();
        assert!(fl_write(model, long.as_ptr(), 5).is_null());
        assert_eq!(error(), "outside of the tensor");
        assert!(fl_write(model, c"\xff".as_ptr(), 5).is_null());
        assert!(fl_write(model, null(), 5).is_null());
        assert_eq!(error(), "the prompt is null");
        fl_model_free(model);
        assert_eq!(CStr::from_ptr(first), CStr::from_ptr(again));
        assert!(CStr::from_ptr(first).to_bytes().starts_with(b"abc"));
        fl_text_free(first);
        fl_text_free(again);
    }
}

#[test]
fn nothing_is_not_a_model() {
    let (weights, words) = files();
    let n = weights.len() - 1;
    // SAFETY: the sizes are right or too small, and null is allowed.
    unsafe {
        let model =
            fl_model_new(weights.as_ptr(), n, words.as_ptr(), 100);
        assert!(model.is_null());
        assert!(error().contains("bytes"), "{}", error());
        assert!(fl_model_new(null(), 5, null(), 5).is_null());
        assert!(fl_write(null(), c"a".as_ptr(), 1).is_null());
        assert_eq!(error(), "the model is null");
        fl_model_free(null_mut());
        fl_text_free(null_mut());
    }
}
