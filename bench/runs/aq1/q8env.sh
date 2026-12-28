export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64 WM_Q8_PLANES=1 WM_GRAPH=1 WM_MAX_CTX=${WM_MAX_CTX:-8192}
AT=/nvme/stratarustus-data/models/atomicchat-qwen4-35b-a3b; A6=$AT/trunk40-AtomicChat-Uncensored-v6-repair-Q6_K.gguf; A8=$AT/trunk40-AtomicChat-Uncensored-v6-repair-Q8_0.gguf
PLE=/nvme/stratarustus-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf; OLD=/nvme/strata-nemochonk/target75/release/strata-wm; NEW=/nvme/strata-nemochonk/target-q8/release/strata-wm
