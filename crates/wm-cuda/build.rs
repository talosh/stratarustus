// Builds kernels/*.cu with nvcc for sm_61 into a static library and links cudart.
// CUDA_HOME (default /usr/local/cuda-12.9) selects the toolkit; WM_CUDA_ARCH overrides sm_61.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let cuda = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda-12.9".into());
    let arch = std::env::var("WM_CUDA_ARCH").unwrap_or_else(|_| "sm_61".into());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let mut objs = vec![];
    let mut srcs: Vec<_> = std::fs::read_dir("kernels")
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    srcs.sort();
    for src in srcs {
        println!("cargo:rerun-if-changed={}", src.display());
        if src.extension().map(|e| e != "cu").unwrap_or(true) {
            continue;
        }
        let obj = out.join(src.file_stem().unwrap()).with_extension("o");
        let st = Command::new(format!("{cuda}/bin/nvcc"))
            .args([
                "-O3",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC,-mno-avx",
                "-c",
                &format!("-arch={arch}"),
                "-lineinfo",
            ])
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("nvcc not found (set CUDA_HOME)");
        assert!(st.success(), "nvcc failed on {}", src.display());
        objs.push(obj);
    }
    let lib = out.join("libwmcuda.a");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new("ar")
        .arg("crs")
        .arg(&lib)
        .args(&objs)
        .status()
        .unwrap();
    assert!(st.success());
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels"); // new files, not only edits
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=wmcuda");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
