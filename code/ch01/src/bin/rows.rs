//! A vector of vectors against one buffer.
#![forbid(unsafe_code)]

fn main() {
    // ANCHOR: nested
    let nested = vec![vec![0.0_f32; 4]; 1000];
    let headers = size_of_val(nested.as_slice());
    let numbers: usize =
        nested.iter().map(|row| size_of_val(row.as_slice())).sum();
    // ANCHOR_END: nested
    println!("bytes for the numbers: {numbers}");
    println!("bytes for the headers: {headers}");
    // ANCHOR: ragged
    let ragged = [vec![1.0, 2.0, 3.0], vec![4.0, 5.0]];
    let column: Vec<Option<&f32>> =
        ragged.iter().map(|row| row.get(2)).collect();
    println!("the third column: {column:?}");
    // ANCHOR_END: ragged
}
