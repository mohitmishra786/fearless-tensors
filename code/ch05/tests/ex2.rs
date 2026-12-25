#[cfg_attr(feature = "starter", path = "../exercises/ex2_order.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex2_order.rs"
)]
mod answer;

use answer::in_order;

#[test]
fn same_as_the_standard_library() {
    let lists: [&[u32]; 7] = [
        &[],
        &[7],
        &[1, 2],
        &[2, 1],
        &[1, 1, 1],
        &[1, 2, 3, 4, 3],
        &[5, 1, 2, 3],
    ];
    for list in lists {
        assert_eq!(in_order(list), list.is_sorted(), "{list:?}");
    }
}
