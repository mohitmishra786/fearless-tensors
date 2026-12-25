//! The library for programs in C. The header is `include/fearless.h`.
//!
//! No panic leaves a function of this file, and every pointer from
//! outside is used in this file only.
#![warn(missing_docs)]

use std::any::Any;
use std::cell::RefCell;
use std::error::Error;
use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use tensor::llama::{self, Config, Weights};
use tensor::model::largest;
use tensor::tokenizer::{BEGIN, Tokenizer};
use tensor::{Cpu, Layout, Packed, View, ViewMut};

/// Changes when an old program would no longer work
const VERSION: u32 = 1;

// ANCHOR: guard
thread_local! {
    static LAST: RefCell<CString> = RefCell::default();
}

/// Remember why a function failed. A text for C cannot have a zero
/// byte inside.
fn remember(error: &str) {
    let text = CString::new(error.replace('\0', " "));
    LAST.set(text.unwrap_or_default());
}

/// Run `f`. An error and a panic both become `None`.
fn guard<T>(
    f: impl FnOnce() -> Result<T, Box<dyn Error>>,
) -> Option<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => return Some(value),
        Ok(Err(error)) => remember(&error.to_string()),
        Err(panic) => remember(&format!("panic: {}", message(&*panic))),
    }
    None
}

/// The text of a panic
fn message(panic: &(dyn Any + Send)) -> &str {
    let text = panic.downcast_ref::<String>().map(String::as_str);
    text.or(panic.downcast_ref::<&str>().copied()).unwrap_or("?")
}
// ANCHOR_END: guard

/// The version of this interface
#[unsafe(no_mangle)]
pub extern "C" fn fl_version() -> u32 {
    VERSION
}

/// Why the last function of this thread failed
#[unsafe(no_mangle)]
pub extern "C" fn fl_error() -> *const c_char {
    // The text stays where it is until somebody calls `remember`.
    LAST.with_borrow(|text| text.as_ptr())
}

// ANCHOR: numbers
/// The numbers of a caller
///
/// # Safety
///
/// If `start` is not null, `count` values are there, and nobody writes
/// to them during `'a`.
unsafe fn numbers<'a, T>(
    start: *const T,
    count: usize,
) -> Result<&'a [T], Box<dyn Error>> {
    check(start, count)?;
    // SAFETY: the pointer is not null, it is aligned, and the length
    // fits into the address space. The caller promises the rest.
    Ok(unsafe { std::slice::from_raw_parts(start, count) })
}

// ANCHOR_END: numbers
// ANCHOR: check
/// What can be seen from the pointer alone
fn check<T>(
    start: *const T,
    count: usize,
) -> Result<(), Box<dyn Error>> {
    if start.is_null() {
        return Err("a pointer is null".into());
    }
    if !start.is_aligned() {
        return Err("a pointer is not aligned".into());
    }
    let size = count.checked_mul(size_of::<T>());
    if size.is_none_or(|size| size > isize::MAX as usize) {
        return Err("a buffer is too large".into());
    }
    Ok(())
}
// ANCHOR_END: check

// ANCHOR: matmul
/// `to += a * b`, with buffers of the caller
///
/// # Safety
///
/// `a` has `m * k` numbers, `b` has `k * n` and `to` has `m * n`, and
/// all of them were written before. During the call nobody else uses
/// them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fl_matmul(
    a: *const f32,
    b: *const f32,
    to: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> c_int {
    // ANCHOR_END: matmul
    // ANCHOR: body
    let result = guard(|| {
        let shapes = [[m, k], [k, n], [m, n]];
        let [a_size, b_size, size] =
            shapes.map(|[x, y]| x.saturating_mul(y));
        check(to, size)?;
        // SAFETY: the caller promises these sizes.
        let (a, b) =
            unsafe { (numbers(a, a_size)?, numbers(b, b_size)?) };
        apart(a, to, size)?;
        apart(b, to, size)?;
        // SAFETY: `check` and `apart` have seen the pointer, and the
        // caller promises the rest.
        let to = unsafe { std::slice::from_raw_parts_mut(to, size) };
        let [a_shape, b_shape, shape] = &shapes;
        let a = View::new(a, Layout::contiguous(a_shape)?)?;
        let b = View::new(b, Layout::contiguous(b_shape)?)?;
        let to = ViewMut::new(to, Layout::contiguous(shape)?)?;
        Ok(Packed::new().on(Cpu::detect()).matmul(a, b, to)?)
    });
    c_int::from(result.is_some())
    // ANCHOR_END: body
}

/// Refuse a buffer for the result that overlaps with an argument.
fn apart(
    x: &[f32],
    to: *const f32,
    size: usize,
) -> Result<(), Box<dyn Error>> {
    let (x, to) = (x.as_ptr_range(), to..to.wrapping_add(size));
    if x.start < to.end && to.start < x.end {
        return Err("the result overlaps with an argument".into());
    }
    Ok(())
}

// ANCHOR: model
/// Everything that belongs to a model. C knows only its address.
pub struct FlModel {
    config: Config,
    weights: Weights,
    words: Tokenizer,
}
// ANCHOR_END: model

// ANCHOR: new
/// Read a model from the bytes of its two files.
///
/// # Safety
///
/// Both buffers have the sizes that are given. Nobody writes to them
/// during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fl_model_new(
    weights: *const u8,
    weights_size: usize,
    words: *const u8,
    words_size: usize,
) -> *mut FlModel {
    let model = guard(|| {
        // SAFETY: the caller promises these sizes.
        let (weights, words) = unsafe {
            (
                numbers(weights, weights_size)?,
                numbers(words, words_size)?,
            )
        };
        let (config, weights) = llama::load(weights)?;
        let words = Tokenizer::parse(words, config.words)?;
        Ok(Box::new(FlModel { config, weights, words }))
    });
    model.map_or(std::ptr::null_mut(), Box::into_raw)
}
// ANCHOR_END: new

// ANCHOR: free
/// Give a model back. A null pointer is allowed.
///
/// # Safety
///
/// `model` is from `fl_model_new`. It was not given back before, and
/// nobody uses it any more.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fl_model_free(model: *mut FlModel) {
    if !model.is_null() {
        // SAFETY: `Box::into_raw` has made it, and the caller gives it
        // back once.
        drop(unsafe { Box::from_raw(model) });
    }
}
// ANCHOR_END: free

// ANCHOR: write
/// Go on after a prompt with up to `tokens` tokens.
///
/// # Safety
///
/// `model` is from `fl_model_new` and was not given back. `prompt` is a
/// text that ends with a zero byte.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fl_write(
    model: *const FlModel,
    prompt: *const c_char,
    tokens: usize,
) -> *mut c_char {
    let text = guard(|| {
        if prompt.is_null() {
            return Err("the prompt is null".into());
        }
        // SAFETY: the caller promises both, and null is an error.
        let (model, prompt) =
            unsafe { (model.as_ref(), CStr::from_ptr(prompt)) };
        let FlModel { config, weights, words } =
            model.ok_or("the model is null")?;
        let model = weights.model(config)?;
        let mut all = words.encode(prompt.to_str()?);
        let story = model.story(Cpu::detect(), &all, |s| largest(s))?;
        for token in story.take(tokens) {
            match token? {
                BEGIN => break,
                token => all.push(token),
            }
        }
        Ok(CString::new(words.text(&all))?)
    });
    text.map_or(std::ptr::null_mut(), CString::into_raw)
}

/// Give a text back. A null pointer is allowed.
///
/// # Safety
///
/// `text` is from `fl_write`. It was not given back before, and it has
/// the same length as then.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fl_text_free(text: *mut c_char) {
    if !text.is_null() {
        // SAFETY: `CString::into_raw` has made it, and the caller gives
        // it back once.
        drop(unsafe { CString::from_raw(text) });
    }
}
// ANCHOR_END: write
