//! Two exclusive references to one element, made by a stride of 0. The
//! result depends on the build profile.

// ANCHOR: write_both
#[inline(never)]
fn write_both(a: &mut i32, b: &mut i32) -> i32 {
    *a = 1;
    *b = 2;
    *a
}
// ANCHOR_END: write_both

// ANCHOR: pair
/// The elements at positions 0 and `stride`.
fn pair(data: &mut [i32], stride: usize) -> (&mut i32, &mut i32) {
    assert!(stride < data.len());
    let first = data.as_mut_ptr();
    // SAFETY: not given for a stride of 0. Both pointers are inside,
    // and then they are the same.
    unsafe { (&mut *first, &mut *first.add(stride)) }
}
// ANCHOR_END: pair

fn main() {
    // ANCHOR: main
    for stride in [1, 0] {
        let mut data = [0; 4];
        let (a, b) = pair(&mut data, stride);
        let returned = write_both(a, b);
        println!("stride {stride}: {returned}, buffer {data:?}");
    }
    // ANCHOR_END: main
}
