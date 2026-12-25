//! A small file in the format `safetensors`, byte by byte.
#![forbid(unsafe_code)]

use tensor::testing::safetensors_file;
use tensor::{FileError, SafeTensors};

// ANCHOR: main
fn main() -> Result<(), FileError> {
    let header =
        r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let data = [1.0_f32, 2.5].map(f32::to_le_bytes).concat();
    let file = safetensors_file(header, &data);

    for (n, line) in file.chunks(16).enumerate() {
        let hex = line.iter().map(|b| format!("{b:02x}"));
        let hex: Vec<_> = hex.collect();
        let text = line.iter().map(|&b| match b {
            b' '..=b'~' => char::from(b),
            _ => '.',
        });
        let (hex, text) = (hex.join(" "), text.collect::<String>());
        println!("{:3}  {hex:47}  {text}", 16 * n);
    }
    let w = SafeTensors::parse(&file)?.tensor("w")?;
    println!("{:?}", w.as_slice());
    Ok(())
}
// ANCHOR_END: main
