//! What the library says about files that are not right.
#![forbid(unsafe_code)]

use tensor::testing::{llama_file, safetensors_file};
use tensor::{SafeTensors, llama};

// ANCHOR: llama
fn main() {
    let million = 1 << 20;
    let headers = [
        [million, 1, 1, 1, 1, million, 1],
        [i32::MAX - 1, 1, i32::MAX, 1, 1, i32::MAX, 1],
        [288, 768, 6, 7, 7, 32000, 256],
        [288, 768, -6, 6, 6, 32000, 256],
    ];
    for header in headers {
        let result = llama::load(&llama_file(header, 0));
        println!("{}", result.err().unwrap());
    }
    // ANCHOR_END: llama
    println!();
    // ANCHOR: safetensors
    let entry = |name: &str, shape: &str, place: &str| {
        let shape = format!(r#""shape":{shape}"#);
        let place = format!(r#""data_offsets":{place}"#);
        format!(r#""{name}":{{"dtype":"F32",{shape},{place}}}"#)
    };
    let headers = [
        [entry("a", "[2]", "[0,8]"), entry("b", "[2]", "[4,12]")],
        [entry("a", "[2]", "[0,8]"), entry("b", "[1]", "[12,16]")],
        [entry("a", "[4]", "[0,8]"), entry("b", "[2]", "[8,16]")],
        [entry("a", "[2]", "[0,8]"), entry("b", "[2]", "[8,99]")],
        [entry("a", "[2", "[0,8]"), entry("b", "[2]", "[8,16]")],
    ];
    for [a, b] in headers {
        let file = safetensors_file(&format!("{{{a},{b}}}"), &[0; 16]);
        println!("{}", SafeTensors::parse(&file).err().unwrap());
    }
}
// ANCHOR_END: safetensors
