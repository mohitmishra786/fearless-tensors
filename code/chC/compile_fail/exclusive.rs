struct Node<'a> {
    value: f32,
    from: Vec<&'a mut Node<'a>>,
}

fn sum<'a>(a: &'a mut Node<'a>, b: &'a mut Node<'a>) -> Node<'a> {
    Node { value: a.value + b.value, from: vec![a, b] }
}

fn main() {
    // ANCHOR: main
    let mut a = Node { value: 1.0, from: vec![] };
    let b = sum(&mut a, &mut a); // a + a
    // ANCHOR_END: main
    println!("{} {}", b.value, b.from.len());
}
