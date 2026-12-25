//! Appendix A. The model of chapter 16 for a page in a browser.
//!
//! There is no `unsafe` block. The exception below is for `no_mangle`.
#![allow(unsafe_code)]

use std::cell::RefCell;
use std::error::Error;
use std::ptr::null_mut;
use tensor::model::{Model, Story, largest};
use tensor::tokenizer::{BEGIN, Tokenizer};
use tensor::{Cpu, View, llama};

// ANCHOR: state
type M = View<'static, f32>;
type Choose = fn(&mut [f32]) -> usize;

/// Everything that the page works with
#[derive(Default)]
struct Page {
    /// The weights, the vocabulary and the prompt, as bytes
    input: [Vec<u8>; 3],
    model: Option<(&'static Model<'static, M>, &'static Tokenizer)>,
    /// The story, and the last token that was written
    story: Option<(Story<'static, 'static, M, Choose>, usize)>,
    /// A piece of the story, or the text of an error
    output: Vec<u8>,
}

thread_local! {
    static PAGE: RefCell<Page> = RefCell::default();
}
// ANCHOR_END: state

// ANCHOR: input
/// Make room for `size` bytes, and return their address. The page
/// writes to them: 0 for the weights, 1 for the vocabulary, 2 for a
/// prompt.
#[unsafe(no_mangle)]
pub extern "C" fn page_input(which: usize, size: usize) -> *mut u8 {
    PAGE.with_borrow_mut(|page| {
        let Some(input) = page.input.get_mut(which) else {
            return null_mut();
        };
        *input = vec![0; size];
        input.as_mut_ptr()
    })
}

// ANCHOR_END: input

// ANCHOR: output
/// Where the text of the last answer is
#[unsafe(no_mangle)]
pub extern "C" fn page_output() -> *const u8 {
    PAGE.with_borrow(|page| page.output.as_ptr())
}

/// Run `f`, which may write to the output. Returns the length of the
/// text, or less than zero for the text of an error.
fn answer(f: fn(&mut Page) -> Result<(), Box<dyn Error>>) -> isize {
    PAGE.with_borrow_mut(|page| {
        page.output.clear();
        if let Err(error) = f(page) {
            page.output = error.to_string().into_bytes();
            return -page.output.len().cast_signed();
        }
        page.output.len().cast_signed()
    })
}
// ANCHOR_END: output

// ANCHOR: open
/// Read the model from the first two inputs. It stays until the page
/// is closed.
#[unsafe(no_mangle)]
pub extern "C" fn page_open() -> isize {
    answer(|page| {
        let [weights, words, _] = std::mem::take(&mut page.input);
        let (config, weights) = llama::load(&weights)?;
        let words = Tokenizer::parse(&words, config.words)?;
        let weights = Box::leak(Box::new(weights));
        let model = Box::leak(Box::new(weights.model(&config)?));
        page.model = Some((model, Box::leak(Box::new(words))));
        Ok(())
    })
}
// ANCHOR_END: open

// ANCHOR: write
/// Begin a story with the prompt, and give its text back.
#[unsafe(no_mangle)]
pub extern "C" fn page_start() -> isize {
    answer(|page| {
        let (model, words) = page.model.ok_or("there is no model")?;
        let prompt = str::from_utf8(&page.input[2])?;
        let tokens = words.encode(prompt);
        let last = tokens.last().copied().unwrap_or(BEGIN);
        let choose: Choose = |scores| largest(scores);
        let story = model.story(Cpu::detect(), &tokens, choose)?;
        page.output = words.text(&tokens).into_bytes();
        page.story = Some((story, last));
        Ok(())
    })
}

// ANCHOR_END: write

// ANCHOR: next
/// The next piece of the story. It is empty at the end.
#[unsafe(no_mangle)]
pub extern "C" fn page_next() -> isize {
    answer(|page| {
        let (_, words) = page.model.ok_or("there is no model")?;
        let (story, last) = page.story.as_mut().ok_or("no story")?;
        while page.output.is_empty() {
            match story.next().transpose()? {
                None | Some(BEGIN) => {
                    page.story = None;
                    break;
                }
                Some(token) => {
                    words.decode(*last, token, &mut page.output);
                    *last = token;
                }
            }
        }
        Ok(())
    })
}
// ANCHOR_END: next
