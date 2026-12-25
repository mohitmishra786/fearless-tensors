//! Two versions of the kernel for Arm64. Other processors have only the
//! first line of the table.
use bench::Summary;

fn main() {
    println!("version,depth,ghz,{}", Summary::COLUMNS);
    #[cfg(target_arch = "aarch64")]
    for depth in [256, 512] {
        use bench::{clock_ghz, time};
        use std::hint::black_box;

        let a = vec![0.5_f32; 8 * depth];
        let b = vec![0.5_f32; 12 * depth];
        let show = |name, s| {
            println!("{name},{depth},{:.4},{s}", clock_ghz());
        };
        let s = time(|| {
            tensor::kernels::tile::<8, 12>(black_box(&a), black_box(&b))
        });
        show("ours", s);
        // SAFETY: every Arm64 processor that we use has NEON.
        #[allow(unsafe_code)]
        let s = time(|| unsafe {
            tensor::neon::tile(black_box(&a), black_box(&b))
        });
        show("by lane", s);
    }
}
