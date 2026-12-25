//! A mapped file has the bytes of the file.
#![cfg(unix)]

use ch14::map::{Mapped, as_floats};
use std::fs;

#[test]
fn all_bytes_are_there() {
    let path = std::env::temp_dir().join("fearless-map-test.bin");
    let bytes: Vec<u8> = (0..20_000_u32).map(|n| n as u8).collect();
    fs::write(&path, &bytes).unwrap();
    let file = fs::File::open(&path).unwrap();
    // SAFETY: only this test knows the file.
    let map = unsafe { Mapped::new(&file).unwrap() };
    assert_eq!(map.bytes(), bytes);
    drop(map);
    // SAFETY: as above. A directory cannot be mapped.
    let wrong = unsafe {
        Mapped::new(&fs::File::open(std::env::temp_dir()).unwrap())
    };
    assert!(wrong.is_err());
    fs::remove_file(path).unwrap();
}

#[test]
fn floats_need_their_place() {
    let numbers = [1.0_f32, 2.0, 3.0];
    let bytes = numbers.map(f32::to_le_bytes);
    // At a multiple of 4, whatever the array of bytes has chosen
    let mut place = [0_u8; 20];
    let start = place.as_ptr().align_offset(4);
    place[start..][..12].copy_from_slice(bytes.as_flattened());
    assert_eq!(as_floats(&place[start..][..12]), Some(&numbers[..]));
    assert_eq!(as_floats(&place[start + 1..][..8]), None);
    assert_eq!(as_floats(&place[start..][..7]), None);
}
