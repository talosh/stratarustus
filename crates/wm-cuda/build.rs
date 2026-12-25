// Builds kernels/*.cu with nvcc into a static library and links cudart.
// CUDA_HOME (default /usr/local/cuda-12.9) selects the toolkit; WM_CUDA_ARCH the cards (default sm_61,sm_75: both machines; a build for
// sm_61 alone computes garbage on a Turing card, so it is only for builds that stay on the P5000 machine). A comma list builds a fat binary with one -gencode per architecture; a single value keeps -arch=<value>.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let cuda = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda-12.9".into());
    let arch = std::env::var("WM_CUDA_ARCH").unwrap_or_else(|_| "sm_61,sm_75".into());
    let archs: Vec<&str> = arch.split(',').map(str::trim).filter(|a| !a.is_empty()).collect();
    let arch_args: Vec<String> = if archs.len() == 1 {
        vec![format!("-arch={}", archs[0])]
    } else {
        archs
            .iter()
            .map(|a| format!("-gencode=arch=compute_{0},code={1}", a.trim_start_matches("sm_"), a))
            .collect()
    };
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let mut srcs: Vec<_> = std::fs::read_dir("kernels").unwrap().map(|e| e.unwrap().path()).collect();
    srcs.sort();
    srcs.iter().for_each(|s| println!("cargo:rerun-if-changed={}", s.display()));
    srcs.retain(|s| s.extension().is_some_and(|e| e == "cu"));
    let objs: Vec<PathBuf> = srcs.iter().map(|s| out.join(s.file_stem().unwrap()).with_extension("o")).collect();
    // cargo's job count, at most 12: one nvcc takes up to ~1 GB
    let jobs = std::env::var("NUM_JOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize).clamp(1, 12);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..jobs {
            sc.spawn(|| {
                while let Some(i) = Some(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)).filter(|&i| i < srcs.len()) {
                    let st = Command::new(format!("{cuda}/bin/nvcc"))
                        .args(["-O3", "-std=c++17", "-Xcompiler", "-fPIC,-mno-avx", "-c", "-lineinfo"])
                        .args(&arch_args)
                        .arg(&srcs[i])
                        .arg("-o")
                        .arg(&objs[i])
                        .status()
                        .expect("nvcc not found (set CUDA_HOME)");
                    assert!(st.success(), "nvcc failed on {}", srcs[i].display());
                }
            });
        }
    });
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
    println!("cargo:rerun-if-env-changed=WM_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=kernels"); // new files, not only edits
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=wmcuda");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
