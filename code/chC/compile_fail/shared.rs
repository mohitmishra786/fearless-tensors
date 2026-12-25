// ANCHOR: main
/// A number, and the numbers it was made of
struct Node<'a> {
    value: f32,
    gradient: f32,
    from: Vec<&'a Node<'a>>,
}

/// The gradient of a sum goes to each of its parts.
fn back(sum: &Node) {
    for part in &sum.from {
        part.gradient += sum.gradient;
    }
}
// ANCHOR_END: main

fn main() {
    let a = Node { value: 1.0, gradient: 0.0, from: vec![] };
    let b = Node { value: 2.0, gradient: 1.0, from: vec![&a, &a] };
    back(&b);
    println!("{} {}", b.value, a.gradient);
}
