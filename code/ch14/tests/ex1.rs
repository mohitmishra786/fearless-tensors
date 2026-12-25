#[cfg_attr(feature = "starter", path = "../exercises/ex1_short.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_short.rs"
)]
mod answer;

use answer::{accepts, craft};
use tensor::testing::llama_file;
use tensor::{FileError, llama};

#[test]
fn a_header_and_nothing_else() {
    let (dim, words) = craft();
    let sizes = 1..=1_000_000;
    assert!(sizes.contains(&dim) && sizes.contains(&words));
    assert!(accepts(dim, words, 28), "the check works for this file");
    // The library is not impressed.
    let header = [dim as i32, 1, 1, 1, 1, words as i32, 1];
    let error = llama::load(&llama_file(header, 0)).err().unwrap();
    assert!(!matches!(error, FileError::Memory(_)), "{error}");
}
