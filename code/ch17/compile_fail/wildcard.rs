use tensor::TensorError;

// ANCHOR: main
/// Can the caller repair it?
fn repair(error: &TensorError) -> bool {
    match error {
        TensorError::NeedsCopy | TensorError::NotContiguous => true,
        TensorError::Dimensions(_)
        | TensorError::TooLarge
        | TensorError::OutOfMemory
        | TensorError::Count { .. }
        | TensorError::OutOfRange
        | TensorError::Overlap
        | TensorError::NotFinite => false,
    }
}
// ANCHOR_END: main

fn main() {
    println!("{}", repair(&TensorError::NeedsCopy));
}
