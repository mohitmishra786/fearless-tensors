//! Chapter 14. A reader that believes its file, and a file in memory
//! without a copy.
#[cfg(unix)]
pub mod map;

// ANCHOR: naive
/// The first matrix of a file, read by somebody who trusts it
pub fn load_naive(file: &[u8]) -> Vec<f32> {
    let field = |i: usize| {
        let bytes = file[4 * i..][..4].try_into().unwrap();
        i32::from_le_bytes(bytes) as usize
    };
    let (dim, words) = (field(0), field(5));
    let mut matrix = vec![0.0; words * dim];
    let (numbers, _) = file[28..].as_chunks::<4>();
    for (to, from) in matrix.iter_mut().zip(numbers) {
        *to = f32::from_le_bytes(*from);
    }
    matrix
}
// ANCHOR_END: naive
