//! A known number of cycles, to compare with a hardware counter.
#![forbid(unsafe_code)]

fn main() {
    println!("{}", bench::chain(1_000_000_000));
}
