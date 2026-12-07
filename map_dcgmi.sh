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

# Slurm gives a MIG job a MIG UUID (usually through CUDA_VISIBLE_DEVICES).
# DCGM does not accept that UUID directly:
#   * `dcgmi discovery -c` prints the parent GPU UUID and the GPU-instance
#     placement, but it does NOT print MIG UUIDs.
#   * `dcgmi dmon -i` needs a GPU-instance selector, not the MIG UUID and not
#     the parent GPU index (the parent GPU gives whole-GPU, not MIG, stats).
# So map MIG UUID -> parent GPU + MIG device with `nvidia-smi -L`, then use the
# corresponding DCGM GPU-instance entity.

INTERVAL_MS=5000
OUTPUT_CSV="mig_mem_${SLURM_JOB_ID}.csv"
RAW_DMON="${OUTPUT_CSV}.raw"

# Keep diagnostic copies (these are the same files collected in share_dir/).
dcgmi discovery -c > dcgmi_out.txt 2>&1
dcgmi dmon -e 252 -i 0 -d 1000 -c 1 > dcgmi_parent_out.txt 2>&1
nvidia-smi -L > nvsmiL_out.txt 2>&1

# ---- 1. Resolve the MIG UUID assigned by Slurm ----
# CUDA_VISIBLE_DEVICES is what the job actually uses; the Slurm variables are
# fallbacks.  Each can be a comma-separated list.
MIG_UUID=""
for candidate in "${CUDA_VISIBLE_DEVICES:-}" "${SLURM_JOB_GPUS:-}" "${SLURM_GPUS_ON_NODE:-}"; do
    MIG_UUID=$(printf '%s\n' "$candidate" | tr ',' '\n' | grep -m1 '^MIG-' || true)
    [[ -n "$MIG_UUID" ]] && break
done

if [[ -z "$MIG_UUID" ]]; then
    echo "Error: no MIG UUID found in CUDA_VISIBLE_DEVICES, SLURM_JOB_GPUS, or SLURM_GPUS_ON_NODE." >&2
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}" >&2
    echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}" >&2
    exit 1
fi

echo "MIG UUID: $MIG_UUID"

# ---- 2. Map the MIG UUID to its parent GPU and MIG device ----
# nvidia-smi -L example:
#   GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-ca56...)
#     MIG 1g.20gb     Device  0: (UUID: MIG-43a4...)
# DCGM refers to the same MIG device by the placement "I <gpu>/<device + 1>".
GPU_INDEX=""
GPU_UUID=""
DEVICE_INDEX=""
CUR_GPU_INDEX=""
CUR_GPU_UUID=""
while IFS= read -r line; do
    if [[ "$line" =~ ^GPU[[:space:]]+([0-9]+): ]]; then
        CUR_GPU_INDEX="${BASH_REMATCH[1]}"
        CUR_GPU_UUID=""
        if [[ "$line" =~ UUID:[[:space:]]+(GPU-[A-Za-z0-9-]+) ]]; then
            CUR_GPU_UUID="${BASH_REMATCH[1]}"
        fi
    elif [[ "$line" == *"$MIG_UUID"* ]]; then
        GPU_INDEX="$CUR_GPU_INDEX"
        GPU_UUID="$CUR_GPU_UUID"
        if [[ "$line" =~ Device[[:space:]]+([0-9]+) ]]; then
            DEVICE_INDEX="${BASH_REMATCH[1]}"
        elif [[ "$line" =~ MIG-GPU-[^/]+/([0-9]+)/([0-9]+) ]]; then
            # Older driver notation: MIG-GPU-<uuid>/<gpu-instance>/<compute-instance>
            DEVICE_INDEX="$(( BASH_REMATCH[1] - 1 ))"
        fi
        break
    fi
done < nvsmiL_out.txt

if [[ -z "$GPU_INDEX" || -z "$DEVICE_INDEX" ]]; then
    echo "Error: could not map MIG UUID $MIG_UUID to a GPU/MIG device in nvidia-smi -L." >&2
    cat nvsmiL_out.txt >&2
    exit 1
fi

INSTANCE_INDEX=$(( DEVICE_INDEX + 1 ))
DCGM_PLACEMENT="${GPU_INDEX}/${INSTANCE_INDEX}"
DCGM_SELECTOR="$DCGM_PLACEMENT"
echo "Parent GPU: ${GPU_INDEX} (${GPU_UUID}), MIG device ${DEVICE_INDEX} -> DCGM placement ${DCGM_PLACEMENT}"

# ---- 3. Find the numeric DCGM EntityID for that GPU instance ----
# Match the parent GPU UUID and the placement number, not the MIG UUID.
DCGM_ENTITY_ID=$(awk -v uuid="$GPU_UUID" -v gpu="$GPU_INDEX" -v inst="$INSTANCE_INDEX" '
    /GPU GPU-/ {
        in_target_gpu = index($0, uuid) ? 1 : 0
        next
    }
    in_target_gpu && index($0, "GPU Instance") && index($0, "EntityID:") && $0 ~ (" I " gpu "/" inst "([^0-9]|$)") {
        if (match($0, /EntityID: [0-9]+/)) {
            print substr($0, RSTART + 10, RLENGTH - 10)
            exit
        }
    }
' dcgmi_out.txt)

# Fall back to the placement alone if the parent-GPU block was not found.
if [[ -z "$DCGM_ENTITY_ID" ]]; then
    DCGM_ENTITY_ID=$(awk -v gpu="$GPU_INDEX" -v inst="$INSTANCE_INDEX" '
        index($0, "GPU Instance") && index($0, "EntityID:") && $0 ~ (" I " gpu "/" inst "([^0-9]|$)") {
            if (match($0, /EntityID: [0-9]+/)) {
                print substr($0, RSTART + 10, RLENGTH - 10)
                exit
            }
        }
    ' dcgmi_out.txt)
fi

# Last fallback: pick the Nth GPU instance under the parent GPU.  This covers
# DCGM versions that number the instances differently from `Device N + 1`.
if [[ -z "$DCGM_ENTITY_ID" ]]; then
    DCGM_ENTITY_ID=$(awk -v uuid="$GPU_UUID" -v want="$INSTANCE_INDEX" '
        /GPU GPU-/ {
            in_target_gpu = index($0, uuid) ? 1 : 0
            next
        }
        in_target_gpu && index($0, "GPU Instance") && index($0, "EntityID:") {
            count++
            if (count == want && match($0, /EntityID: [0-9]+/)) {
                print substr($0, RSTART + 10, RLENGTH - 10)
                exit
            }
        }
    ' dcgmi_out.txt)
fi

if [[ -n "$DCGM_ENTITY_ID" ]]; then
    DCGM_SELECTOR="i:${DCGM_ENTITY_ID}"
    echo "Targeting MIG instance: $DCGM_SELECTOR (placement ${DCGM_PLACEMENT})"
else
    # Newer DCGM releases accept the placement selector directly, e.g. -i 0/1.
    echo "Warning: EntityID not found in dcgmi discovery; using placement selector $DCGM_SELECTOR." >&2
fi

# ---- 4. Start DCGM monitoring for that single MIG instance ----
# Field 252 = DCGM_FI_DEV_FB_USED (framebuffer used in MiB).
START_EPOCH=$(date +%s)
dcgmi dmon -e 252 -i "$DCGM_SELECTOR" -d "$INTERVAL_MS" > "$RAW_DMON" 2>&1 &
DMON_PID=$!

# Fail early if the selector was rejected instead of silently producing no data.
sleep 2
if ! kill -0 "$DMON_PID" 2>/dev/null; then
    echo "Error: dcgmi dmon exited immediately for selector $DCGM_SELECTOR." >&2
    cat "$RAW_DMON" >&2
    exit 1
fi

# ---- 5. Graceful shutdown and CSV formatting ----
cleanup() {
    kill "$DMON_PID" 2>/dev/null
    wait "$DMON_PID" 2>/dev/null

    {
        echo "timestamp,entity_id,mig_uuid,fb_used_mib"
        sample=0
        while IFS= read -r line; do
            [[ "$line" =~ ^[[:space:]]*# ]] && continue
            [[ -z "${line//[[:space:]]/}" ]] && continue
            # Data rows are "GPU 0 <value>", "GPU-I <id> <value>", or
            # "GPU-CI <id> <value>".  The value is always the last field.
            if [[ "$line" =~ ^[[:space:]]*(GPU|GPU-I|GPU-CI)[[:space:]] ]]; then
                read -r -a fields <<< "$line"
                value="${fields[${#fields[@]}-1]}"
                sample=$((sample + 1))
                ts=$((START_EPOCH + sample * INTERVAL_MS / 1000))
                stamp=$(date -d "@$ts" '+%Y-%m-%d %H:%M:%S')
                printf '%s,%s,%s,%s\n' "$stamp" "$DCGM_SELECTOR" "$MIG_UUID" "$value"
            fi
        done < "$RAW_DMON"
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
