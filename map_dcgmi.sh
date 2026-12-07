#!/bin/bash

#SBATCH -N 1
#SBATCH -c 4
#SBATCH -G a100.20gb:1
#SBATCH -t 0-0:02
#SBATCH --mail-type=ALL
#SBATCH --mail-user="lhuan130@asu.edu"

# --job-name=gpu-mem-monitor
# --output=gpu-mem-monitor-%j.out
# --gres=gpu:1  # Adjust to match your MIG resource request

dcgmi discovery -c > dcgmi_out.txt
dcgmi dmon -e 252 -i 0 -d 1000 -c 1 > dcgmi_parent_out.txt
nvidia-smi -L > nvsmiL_out.txt

INTERVAL_MS=5000
OUTPUT_CSV="mig_mem_${SLURM_JOB_ID}.csv"
RAW_DMON="${OUTPUT_CSV}.raw"

# ---- 1. Resolve the MIG UUID assigned by Slurm ----
if [[ -n "$SLURM_JOB_GPUS" && "$SLURM_JOB_GPUS" == MIG-* ]]; then
    MIG_UUID=$(echo "$SLURM_JOB_GPUS" | cut -d',' -f1)
elif [[ "$CUDA_VISIBLE_DEVICES" == MIG-* ]]; then
    MIG_UUID=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d',' -f1)
else
    echo "Error: No MIG UUID found in SLURM_JOB_GPUS or CUDA_VISIBLE_DEVICES." >&2
    exit 1
fi

echo "MIG UUID: $MIG_UUID"

# ---- 2. Extract the DCGM EntityID for that MIG instance ----
DCGM_ENTITY_ID=$(dcgmi discovery -c 2>/dev/null | awk -v uuid="$MIG_UUID" '
    /GPU GPU-/ {
        if ($0 ~ uuid) { in_target_gpu=1; next }
        else { in_target_gpu=0 }
    }
    in_target_gpu && /GPU Instance \(EntityID: [0-9]+\)/ {
        match($0, /EntityID: ([0-9]+)/, arr)
        print arr[1]
        exit
    }
')

if [[ -z "$DCGM_ENTITY_ID" ]]; then
    echo "Error: No GPU Instance line found for MIG UUID $MIG_UUID." >&2
    echo "--- dcgmi discovery -c output ---" >&2
    dcgmi discovery -c >&2
    exit 1
fi

DCGM_SELECTOR="i:${DCGM_ENTITY_ID}"
echo "Targeting MIG instance: $DCGM_SELECTOR"

# ---- 3. Start DCGM monitoring for that single instance ----
# Field 252 = DCGM_FI_DEV_FB_USED (framebuffer used in MiB)
dcgmi dmon -e 252 -i "$DCGM_SELECTOR" -d "$INTERVAL_MS" > "$RAW_DMON" 2>&1 &
DMON_PID=$!

# ---- 4. Graceful shutdown and CSV formatting ----
cleanup() {
    kill "$DMON_PID" 2>/dev/null
    wait "$DMON_PID" 2>/dev/null

    {
        echo "timestamp,entity_id,mig_uuid,fb_used_mib"
        awk -v uuid="$MIG_UUID" -v ent="$DCGM_SELECTOR" '
            /^#Entity/ { next }
            /^[0-9]/ {
                printf "%s,%s,%s,%s\n", strftime("%Y-%m-%d %H:%M:%S"), ent, uuid, $2
            }
        ' "$RAW_DMON"
    } > "$OUTPUT_CSV"

    rm -f "$RAW_DMON"
}
trap cleanup EXIT

# ============================================================
# Your actual workload goes here
# ============================================================
#.venv/bin/python gan/acgan_mnist.py
sleep 15
echo "Workload finished."

# The trap will stop dmon and produce the final CSV.

