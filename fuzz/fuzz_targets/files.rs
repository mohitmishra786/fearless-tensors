//! Both readers get whatever the fuzzer invents.
#![no_main]

// ANCHOR: target
use libfuzzer_sys::fuzz_target;
use tensor::{SafeTensors, llama};

fuzz_target!(|file: &[u8]| {
    let _ = llama::load(file);
    if let Ok(tensors) = SafeTensors::parse(file) {
        for name in tensors.names() {
            let _ = tensors.tensor(name);
        }
    }
});
// ANCHOR_END: target
