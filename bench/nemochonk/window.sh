#!/usr/bin/env bash
# window.sh SECONDS LOG CMD...: stops production, runs CMD on the two RTX 6000 (as devices 0,1), always starts production again
lim=$1; log=$2; shift 2
back() { sudo -n llama-ctl use 144k q6 >/dev/null 2>&1; echo "production: $(systemctl is-active stratarustus@144k)"; }
trap back EXIT
sudo -n llama-ctl use off >/dev/null 2>&1
for i in $(seq 20); do [ "$(nvidia-smi -i 1,2 --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 500 ] && break; sleep 1; done
nvidia-smi -i 1,2 --query-gpu=memory.used --format=csv,noheader
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 timeout "$lim" "$@" > "$log" 2>&1; echo "rc=$?"
