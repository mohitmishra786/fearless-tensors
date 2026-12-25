#[cfg_attr(feature = "starter", path = "../exercises/ex1_slots.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_slots.rs"
)]
mod answer;

use answer::count_all;

#[test]
fn far_apart() {
    let slots = count_all(4, 1000);
    assert_eq!(slots.len(), 4);
    for slot in &slots {
        assert_eq!(slot.get(), 1000);
    }
    for pair in slots.windows(2) {
        let [a, b] = pair else { unreachable!() };
        let distance =
            std::ptr::from_ref(b).addr() - std::ptr::from_ref(a).addr();
        assert!(
            distance >= 128,
            "two slots are only {distance} bytes apart"
        );
    }
}
