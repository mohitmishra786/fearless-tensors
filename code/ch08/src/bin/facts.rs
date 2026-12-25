//! What this processor has, and which level the library chooses.
#![forbid(unsafe_code)]

fn main() {
    println!("{:?}", tensor::Cpu::detect().level());
}
