//! Compile one answer alone and return its assembly.

use std::process::Command;

pub fn assembly(name: &str) -> String {
    let folder = if cfg!(feature = "starter") {
        "exercises"
    } else {
        "solutions"
    };
    let source =
        format!("{}/{folder}/{name}.rs", env!("CARGO_MANIFEST_DIR"));
    let out =
        format!("{}/{folder}-{name}.s", env!("CARGO_TARGET_TMPDIR"));
    let done = Command::new("rustc")
        .args(["--edition", "2024", "--crate-type", "lib", "-O"])
        .args([
            "-F",
            "unsafe-code",
            "--emit",
            "asm",
            "-o",
            &out,
            &source,
        ])
        .output()
        .expect("rustc starts");
    let errors = String::from_utf8_lossy(&done.stderr);
    assert!(done.status.success(), "{errors}");
    std::fs::read_to_string(out).expect("the assembly is there")
}
