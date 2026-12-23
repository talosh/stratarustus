#!/bin/bash
# T101: two engine kernels built by nvcc and by three Rust compilers. Same output bit for bit? Same speed?
#   run.sh build [ref] [rustc] [oxide] [rcuda]     build one or more into $T101_OUT (default target/rust-gpu)
#   run.sh fgemm|mmq <card index or UUID>          time what was built against nvcc's (take the GPU lock first)
# Tools and versions: docs/RUST_GPU.md. CUDA_HOME: 12.x toolkit. oxide: CUDA13 (13.x toolkit), CARGO_OXIDE (its driver).
# rcuda: LLVM_CONFIG (LLVM 7.1).
cd "$(dirname "$0")" && D=$PWD && O=${T101_OUT:-$D/../../target/rust-gpu} && mkdir -p "$O" && O=$(cd "$O" && pwd) && export T101_OUT=$O
C=${CUDA_HOME:-/usr/local/cuda-12.9}; AS="$C/bin/ptxas -arch=sm_75 -O3 -v"
FE=_ZN3ref7fgemm_kIfLi32ELi32ELb0ELb0EEEvPKT_PKfiPfiiii; ME=_ZN3ref8mmq_tc_kILb0EEEvPKhS2_PKaPKfPfiii
info() { grep -E "error|Compiling|registers|spill" | sed 's/^ptxas info *: *//; s/^ */  /'; }
case $1 in
build) shift; for w in "${@:-ref}"; do case $w in
    ref) $C/bin/nvcc -arch=sm_75 -O3 -std=c++17 -cubin -o $O/ref.cubin ref.cu && g++ -O2 -std=c++17 -I$C/include -o $O/harness harness.cpp -L$C/lib64 -lcuda && echo "ref ok" ;;
    rustc) rustup run nightly rustc --target nvptx64-nvidia-cuda --edition 2021 -C target-cpu=sm_75 -Cunsafe-allow-abi-mismatch=target-cpu -C opt-level=3 \
            -C strip=debuginfo --crate-type cdylib -C panic=abort -o $O/k.ptx rustc/k.rs && $AS -o $O/k.cubin $O/k.ptx 2>&1 | info ;;
    oxide) (cd cuda-oxide && CARGO_TARGET_DIR=$O/oxide CUDA_TOOLKIT_PATH=$CUDA13 CUDA_HOME=$CUDA13 LD_LIBRARY_PATH=$CUDA13/lib RUSTC_BOOTSTRAP=1 $CARGO_OXIDE build --arch sm_75 && mv oxk.ptx $O/ && rm -f oxk*.ll .oxk.*) &&
            $AS -o $O/oxk.cubin $O/oxk.ptx 2>&1 | info ;;
    rcuda) (cd rust-cuda && CARGO_TARGET_DIR=$O/rcuda CUDA_HOME=$C CUDA_PATH=$C CUDA_ROOT=$C LD_LIBRARY_PATH=$C/lib64:$C/nvvm/lib64:$($LLVM_CONFIG --libdir) cargo build --release) &&
            $AS -o $O/rck.cubin $O/rck.ptx 2>&1 | info ;;
    esac; done ;;
fgemm|mmq)
    if [ $1 = fgemm ]; then R=$O/ref.cubin,$FE,0; K=fgemm; S=9216; else R=$O/ref.cubin,$ME,0; K=mmq_tc; S=4608; fi
    V=("C++ again=$R"); [ -f $O/k.cubin ] && V+=("rustc nightly=$O/k.cubin,$K,$S"); [ -f $O/k.cubin ] && [ $1 = mmq ] && V+=("rustc, reordered=$O/k.cubin,mmq_tc_g4,$S")
    [ -f $O/oxk.cubin ] && V+=("cuda-oxide=$O/oxk.cubin,$K,0"); [ -f $O/rck.cubin ] && V+=("Rust-CUDA=$O/rck.cubin,$K,0")
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 ROUNDS=${ROUNDS:-16} $O/harness $1 $R "${V[@]}" ;;
*) sed -n 2,6p run.sh ;;
esac
