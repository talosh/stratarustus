use cuda_builder::{CudaBuilder, NvvmArch};
fn main() {
    println!("cargo::rerun-if-changed=kernels");
    let out = std::env::var("T101_OUT").expect("T101_OUT: directory for rck.ptx");
    CudaBuilder::new(concat!(env!("CARGO_MANIFEST_DIR"), "/kernels")).arch(NvvmArch::Compute75).copy_to(format!("{out}/rck.ptx")).build().unwrap();
}
