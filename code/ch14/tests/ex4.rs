#[cfg_attr(feature = "starter", path = "../exercises/ex4_promise.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_promise.rs"
)]
mod answer;

use answer::header;
use std::io::{self, Read};

/// Notes the largest buffer that it was asked to fill
struct Watched<'a> {
    bytes: &'a [u8],
    largest: usize,
}

impl Read for &mut Watched<'_> {
    fn read(&mut self, to: &mut [u8]) -> io::Result<usize> {
        self.largest = self.largest.max(to.len());
        self.bytes.read(to)
    }
}

fn read(length: u64, rest: &[u8]) -> (io::Result<Vec<u8>>, usize) {
    let bytes = [&length.to_le_bytes(), rest].concat();
    let mut input = Watched { bytes: &bytes, largest: 0 };
    let result = header(&mut input);
    (result, input.largest)
}

#[test]
fn right_headers() {
    let long = vec![7; 100_000];
    for rest in [&[][..], b"{}", &long] {
        let (header, _) = read(rest.len() as u64, rest);
        assert_eq!(header.unwrap(), rest);
    }
    assert_eq!(read(2, b"{} and more").0.unwrap(), b"{}");
    assert!(read(3, b"{}").0.is_err());
}

#[test]
fn a_promise_costs_nothing() {
    let (header, largest) = read(1 << 28, b"{}");
    assert!(header.is_err());
    assert!(largest < 1 << 20, "asked for {largest} bytes at once");
}
