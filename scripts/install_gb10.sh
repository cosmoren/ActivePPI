#!/usr/bin/env bash
set -euo pipefail

port=$1
model=$2
revision=$3
mode=${4:-serve}
root="$HOME/.local/share/activeppi"
wheel_version='0.35.0rc1.dev776+g31ee9563f'
wheel_url='https://wheels.vllm.ai/31ee9563f47de4586b86bfc47be879b5d165ebd7/vllm-0.35.0rc1.dev776%2Bg31ee9563f-cp38-abi3-manylinux_2_28_aarch64.whl'
venv="$root/vllm-$wheel_version"
service=activeppi-vllm.service
unit_dir="$HOME/.config/systemd/user"

if [[ $(uname -m) != aarch64 ]]; then
    echo 'GB10 deployment requires ARM64 Linux.' >&2
    exit 1
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
mkdir -p "$root" "$unit_dir"
exec 9>"$root/vllm-deploy.lock"
flock 9

if [[ ! -f "$venv/.installed" ]]; then
    python3 -m venv "$venv"
    "$venv/bin/python" -m pip install --disable-pip-version-check uv
    "$venv/bin/uv" pip install --python "$venv/bin/python" --torch-backend=cu132 "$wheel_url"
    touch "$venv/.installed"
fi

if [[ "$mode" == runtime ]]; then
    exit 0
fi
snapshot="$root/models/${model//\//--}/$revision"
test -f "$snapshot/.complete"

python_include=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
headers="$root/python-headers"
header_environment=''
if [[ ! -r "$python_include/Python.h" ]]; then
    if [[ ! -r "$headers$python_include/Python.h" ]]; then
        python_version=$(dpkg-query -W -f='${Version}' libpython3.12-stdlib)
        metadata=$(apt-cache show "libpython3.12-dev:arm64=$python_version")
        package_path=$(awk '$1 == "Filename:" { print $2; exit }' <<< "$metadata")
        package_sha=$(awk '$1 == "SHA256:" { print $2; exit }' <<< "$metadata")
        package_name=${package_path##*/}
        mkdir -p "$headers"
        archive="$headers/$package_name"
        curl --fail --silent --show-error --location --retry 2 --connect-timeout 10 --output "$archive" \
            "https://launchpad.net/ubuntu/+archive/primary/+files/$package_name"
        printf '%s  %s\n' "$package_sha" "$archive" | sha256sum --check
        dpkg-deb -x "$archive" "$headers"
    fi
    test -r "$headers$python_include/Python.h"
    header_environment="Environment=\"CPATH=$headers$python_include:$headers/usr/include\""
fi

cuda_home="$venv/lib/python3.12/site-packages/nvidia/cu13"
if [[ ! -x "$cuda_home/bin/nvcc" ]]; then
    cuda_home=/usr/local/cuda
else
    if [[ ! -e "$cuda_home/lib/libcudart.so" ]]; then
        ln -s libcudart.so.13 "$cuda_home/lib/libcudart.so"
    fi
    if [[ ! -e "$cuda_home/lib64" ]]; then
        ln -s lib "$cuda_home/lib64"
    fi
fi
cuda_libraries="$cuda_home/lib"
vision_arguments=''
driver_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)
if (( ${driver_version%%.*} < 595 )); then
    compat="$root/cuda-compat-13-2/usr/local/cuda-13.2/compat"
    if [[ -f "$compat/libcuda.so.1" ]] && LD_LIBRARY_PATH="$compat" python3 -c \
        'import ctypes; raise SystemExit(ctypes.CDLL("libcuda.so.1").cuInit(0) != 0)'; then
        cuda_libraries="$compat:$cuda_libraries"
    else
        vision_arguments='--mm-encoder-attn-backend TORCH_SDPA'
    fi
fi

unit=$(cat <<UNIT
[Unit]
Description=ActivePPI local Qwen4 inference
StartLimitIntervalSec=300
StartLimitBurst=3

[Service]
Environment="HF_HUB_OFFLINE=1"
Environment="VLLM_ENGINE_READY_TIMEOUT_S=1800"
Environment="CUDA_HOME=$cuda_home"
Environment="PATH=$venv/bin:$cuda_home/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
Environment="LD_LIBRARY_PATH=$cuda_libraries"
Environment="LIBRARY_PATH=$cuda_home/lib"
$header_environment
ExecStart="$venv/bin/vllm" serve "$snapshot" --served-model-name "$model" --trust-remote-code --host 127.0.0.1 --port $port --max-model-len 8192 --max-num-seqs 2 --gpu-memory-utilization 0.75 --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4 --disable-flashinfer-autotune $vision_arguments
Restart=on-failure
RestartSec=10
TimeoutStopSec=60

[Install]
WantedBy=default.target
UNIT
)
if ! cmp -s "$unit_dir/$service" <(printf '%s\n' "$unit"); then
    printf '%s\n' "$unit" > "$unit_dir/$service"
    systemctl --user daemon-reload
    systemctl --user reset-failed "$service" 2>/dev/null || true
    systemctl --user restart "$service"
fi
systemctl --user enable --now "$service"
