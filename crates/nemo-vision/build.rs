// kernels/tower.cu with nvcc into a static library (as wm-cuda's build.rs); CUDA_HOME, WM_CUDA_ARCH as there.
use std::process::Command;

fn main() {
    let cuda = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda-12.9".into());
    let arch = std::env::var("WM_CUDA_ARCH").unwrap_or_else(|_| "sm_61,sm_75".into());
    let out = std::env::var("OUT_DIR").unwrap();
    let obj = format!("{out}/tower.o");
    let mut nvcc = Command::new(format!("{cuda}/bin/nvcc"));
    nvcc.args(["-O3", "-std=c++17", "-Xcompiler", "-fPIC,-mno-avx", "-c", "kernels/tower.cu", "-o", &obj]);
    for a in arch.split(',').map(str::trim).filter(|a| !a.is_empty()) {
        nvcc.arg(format!("-gencode=arch=compute_{},code={a}", a.trim_start_matches("sm_")));
    }
    assert!(nvcc.status().expect("nvcc not found (set CUDA_HOME)").success(), "nvcc failed");
    let lib = format!("{out}/libnemovis.a");
    let _ = std::fs::remove_file(&lib);
    assert!(Command::new("ar").args(["crs", &lib, &obj]).status().unwrap().success());
    for f in ["build.rs", "kernels/tower.cu", "third_party/stb_image.h"] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=WM_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=nemovis");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/lib64");
}
