#!/bin/bash

#SBATCH -N 1
#SBATCH -c 4
#SBATCH -G a100.20gb:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user="lhuan130@asu.edu"

# -t 0-0:20 #Time must be set in the calling of this script or it will simply allocate poorly

# Slurm gives a MIG job a MIG UUID (usually through CUDA_VISIBLE_DEVICES).
# DCGM does not accept that UUID directly:
#   * `dcgmi discovery -c` prints the parent GPU UUID and the GPU-instance
#     placement, but it does NOT print MIG UUIDs.
#   * `dcgmi dmon -i` needs a GPU-instance selector, not the MIG UUID and not
#     the parent GPU index (the parent GPU gives whole-GPU, not MIG, stats).
# So map MIG UUID -> parent GPU + MIG device with `nvidia-smi -L`, then use the
# corresponding DCGM GPU-instance entity.

# Resolve this script's own directory (the repo base) and refuse to run unless
# launched from there, so the relative paths used below (benchmark/, share_dir/,
# and the $1 test script) resolve correctly.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$PWD" != "$SCRIPT_DIR" ]]; then
    echo "Error: map_dcgmi.sh must be submitted from its own directory." >&2
    echo "  expected: $SCRIPT_DIR" >&2
    echo "  actual:   $PWD" >&2
    echo "  Run: cd \"$SCRIPT_DIR\" && sbatch map_dcgmi.sh tests/<job>.sh" >&2
    exit 1
fi

INTERVAL_MS=1000

# Fields supported at MIG GPU-instance scope:
#   250-254  framebuffer total/free/used/reserved/{used/(tot-res)} (MiB)
#   1001-1005 graphics, SM, occupancy, tensor, and DRAM activity (ratios)
DCGM_FIELDS="250,251,252,253,254,1001,1002,1003,1004,1005"

OUTPUT_CSV="benchmark/mig_mem_${SLURM_JOB_ID}.csv"
RAW_DMON="${OUTPUT_CSV}.raw"

# Keep diagnostic copies (these are the same files collected in share_dir/).
dcgmi discovery -c > share_dir/dcgmi_out.txt 2>&1
dcgmi dmon -e 250 -i 0 -d 1000 -c 1 > share_dir/dcgmi_parent_out.txt 2>&1
nvidia-smi -L > share_dir/nvsmiL_out.txt 2>&1

# ---- 1. Read the MIG devices visible to this job ----
# nvidia-smi -L example:
#   GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-ca56...)
#     MIG 1g.20gb     Device  0: (UUID: MIG-43a4...)
# DCGM refers to the same MIG device by the placement "I <gpu>/<device + 1>".
MIG_UUIDS=()
MIG_GPU_INDEXES=()
MIG_GPU_UUIDS=()
MIG_DEVICE_INDEXES=()
CUR_GPU_INDEX=""
CUR_GPU_UUID=""
while IFS= read -r line; do
    if [[ "$line" =~ ^GPU[[:space:]]+([0-9]+): ]]; then
        CUR_GPU_INDEX="${BASH_REMATCH[1]}"
        CUR_GPU_UUID=""
        if [[ "$line" =~ UUID:[[:space:]]+(GPU-[A-Za-z0-9-]+) ]]; then
            CUR_GPU_UUID="${BASH_REMATCH[1]}"
        fi
    elif [[ "$line" == *MIG-* ]]; then
        if [[ "$line" =~ (MIG-[A-Za-z0-9/-]+) ]]; then
            this_mig_uuid="${BASH_REMATCH[1]}"
        else
            continue
        fi
        if [[ "$line" =~ Device[[:space:]]+([0-9]+) ]]; then
            this_device_index="${BASH_REMATCH[1]}"
        elif [[ "$line" =~ MIG-GPU-[^/]+/([0-9]+)/([0-9]+) ]]; then
            # Older driver notation: MIG-GPU-<uuid>/<gpu-instance>/<compute-instance>
            this_device_index="$(( BASH_REMATCH[1] - 1 ))"
        else
            this_device_index="${#MIG_UUIDS[@]}"
        fi
        MIG_UUIDS+=("$this_mig_uuid")
        MIG_GPU_INDEXES+=("$CUR_GPU_INDEX")
        MIG_GPU_UUIDS+=("$CUR_GPU_UUID")
        MIG_DEVICE_INDEXES+=("$this_device_index")
    fi
done < nvsmiL_out.txt

if (( ${#MIG_UUIDS[@]} == 0 )); then
    echo "Error: nvidia-smi -L did not report any MIG devices." >&2
    cat nvsmiL_out.txt >&2
    exit 1
fi

echo "Slurm allocation: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>} SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "Visible MIG devices (${#MIG_UUIDS[@]}):"
for i in "${!MIG_UUIDS[@]}"; do
    echo "  [$i] parent GPU ${MIG_GPU_INDEXES[$i]} (${MIG_GPU_UUIDS[$i]}), device ${MIG_DEVICE_INDEXES[$i]}, ${MIG_UUIDS[$i]}"
done

# ---- 2. Resolve which visible MIG device belongs to the job ----
# Slurm may expose a MIG UUID directly, or only numeric IDs.  When numeric,
# SLURM_JOB_GPUS is the global GRES device index while CUDA_VISIBLE_DEVICES is
# the index relative to the devices in this job's cgroup.
ENV_MIG_UUID=""
for candidate in "${CUDA_VISIBLE_DEVICES:-}" "${SLURM_JOB_GPUS:-}" "${SLURM_STEP_GPUS:-}"; do
    ENV_MIG_UUID=$(printf '%s\n' "$candidate" | tr ',' '\n' | grep -m1 '^MIG-' || true)
    [[ -n "$ENV_MIG_UUID" ]] && break
done

MIG_INDEX=-1
if [[ -n "$ENV_MIG_UUID" ]]; then
    for i in "${!MIG_UUIDS[@]}"; do
        if [[ "${MIG_UUIDS[$i]}" == "$ENV_MIG_UUID" ]]; then
            MIG_INDEX=$i
            break
        fi
    done
    if (( MIG_INDEX < 0 )); then
        echo "Error: MIG UUID $ENV_MIG_UUID from the environment is not visible in nvidia-smi -L." >&2
        cat nvsmiL_out.txt >&2
        exit 1
    fi
    echo "MIG UUID from environment: $ENV_MIG_UUID"
else
    CUDA_FIRST="${CUDA_VISIBLE_DEVICES%%,*}"
    SLURM_FIRST="${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}"
    SLURM_FIRST="${SLURM_FIRST%%,*}"
    TOTAL=${#MIG_UUIDS[@]}

    ALLOC_COUNT="${SLURM_GPUS_ON_NODE:-}"
    if [[ ! "$ALLOC_COUNT" =~ ^[0-9]+$ ]]; then
        ALLOC_COUNT=$(printf '%s\n' "${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}" | tr ',' '\n' | grep -c '[0-9]' || true)
    fi

    if [[ "$ALLOC_COUNT" =~ ^[0-9]+$ ]] && (( ALLOC_COUNT > 0 && TOTAL == ALLOC_COUNT )) &&
       [[ "$CUDA_FIRST" =~ ^[0-9]+$ ]] && (( CUDA_FIRST < TOTAL )); then
        # nvidia-smi shows only the job's MIG device(s); CUDA's index is local.
        MIG_INDEX="$CUDA_FIRST"
        echo "Resolved CUDA_VISIBLE_DEVICES=$CUDA_FIRST against $TOTAL job-visible MIG device(s)."
    elif [[ "$SLURM_FIRST" =~ ^[0-9]+$ ]] && (( SLURM_FIRST < TOTAL )); then
        # nvidia-smi shows more devices than the job owns; use the global GRES
        # index that Slurm allocated.
        MIG_INDEX="$SLURM_FIRST"
        echo "Resolved global SLURM_JOB_GPUS=$SLURM_FIRST against $TOTAL MIG device(s)."
    elif [[ "$CUDA_FIRST" =~ ^[0-9]+$ ]] && (( CUDA_FIRST < TOTAL )); then
        MIG_INDEX="$CUDA_FIRST"
        echo "Resolved CUDA_VISIBLE_DEVICES=$CUDA_FIRST against $TOTAL MIG device(s)."
    elif [[ "$SLURM_FIRST" =~ ^[0-9]+$ ]]; then
        # Last resort: treat SLURM_JOB_GPUS as a parent GPU index.
        for i in "${!MIG_GPU_INDEXES[@]}"; do
            if [[ "${MIG_GPU_INDEXES[$i]}" == "$SLURM_FIRST" ]]; then
                MIG_INDEX=$i
                echo "Resolved SLURM_JOB_GPUS=$SLURM_FIRST as a parent GPU; using its first MIG device."
                break
            fi
        done
    fi

    if (( MIG_INDEX < 0 )); then
        echo "Error: could not map numeric Slurm GPU allocation to a MIG device." >&2
        echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}" >&2
        echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}" >&2
        echo "SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}" >&2
        echo "Visible MIG devices:" >&2
        for i in "${!MIG_UUIDS[@]}"; do
            echo "  [$i] parent GPU ${MIG_GPU_INDEXES[$i]} (${MIG_GPU_UUIDS[$i]}), device ${MIG_DEVICE_INDEXES[$i]}, ${MIG_UUIDS[$i]}" >&2
        done
        exit 1
    fi
fi

MIG_UUID="${MIG_UUIDS[$MIG_INDEX]}"
GPU_INDEX="${MIG_GPU_INDEXES[$MIG_INDEX]}"
GPU_UUID="${MIG_GPU_UUIDS[$MIG_INDEX]}"
DEVICE_INDEX="${MIG_DEVICE_INDEXES[$MIG_INDEX]}"

INSTANCE_INDEX=$(( DEVICE_INDEX + 1 ))
DCGM_PLACEMENT="${GPU_INDEX}/${INSTANCE_INDEX}"
DCGM_SELECTOR="$DCGM_PLACEMENT"
echo "Selected MIG UUID: ${MIG_UUID}"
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
# All fields in DCGM_FIELDS are supported at MIG GPU-instance scope.
START_EPOCH=$(date +%s)
dcgmi dmon -e "$DCGM_FIELDS" -i "$DCGM_SELECTOR" -d "$INTERVAL_MS" > "$RAW_DMON" 2>&1 &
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
    if [[ -n "${DMON_PID:-}" ]]; then
        kill "$DMON_PID" 2>/dev/null
        wait "$DMON_PID" 2>/dev/null
    fi

    {
        # dmon prints the field names in its first "#Entity ..." header line.
        header_line=$(grep -m1 -E '^#[[:space:]]*Entity' "$RAW_DMON" 2>/dev/null || true)
        header_line="${header_line#*Entity}"
        read -r -a header_fields <<< "$header_line"
        if (( ${#header_fields[@]} == 0 )); then
            IFS=',' read -r -a header_fields <<< "$DCGM_FIELDS"
        fi

        printf 'timestamp,entity_id,mig_uuid'
        for name in "${header_fields[@]}"; do
            printf ',%s' "$name"
        done
        printf '\n'

        # dmon emits one row per selected entity per sampling interval.  We
        # select one MIG entity, so each data row corresponds to one sample.
        sample=0
        data_rows=0
        columns_warned=0
        while IFS= read -r line; do
            [[ "$line" =~ ^[[:space:]]*# ]] && continue
            [[ -z "${line//[[:space:]]/}" ]] && continue
            # Data rows are "GPU 0 <values...>", "GPU-I <id> <values...>", or
            # "GPU-CI <id> <values...>".  Columns 3..N are the metric values.
            if [[ "$line" =~ ^[[:space:]]*(GPU|GPU-I|GPU-CI)[[:space:]] ]]; then
                read -r -a fields <<< "$line"
                value_count=$(( ${#fields[@]} - 2 ))
                if (( value_count != ${#header_fields[@]} )) && (( columns_warned == 0 )); then
                    echo "Warning: dmon row has $value_count values but header has ${#header_fields[@]} columns." >&2
                    columns_warned=1
                fi
                sample=$((sample + 1))
                data_rows=$((data_rows + 1))
                ts=$((START_EPOCH + sample * INTERVAL_MS / 1000))
                stamp=$(date -d "@$ts" '+%Y-%m-%d %H:%M:%S')
                printf '%s,%s,%s' "$stamp" "$DCGM_SELECTOR" "$MIG_UUID"
                for ((j = 2; j < ${#fields[@]}; j++)); do
                    printf ',%s' "${fields[$j]}"
                done
                printf '\n'
            fi
        done < "$RAW_DMON"
    } > "$OUTPUT_CSV"

    if (( data_rows == 0 )); then
        echo "Warning: no dmon data rows parsed; leaving $RAW_DMON for inspection." >&2
    else
        rm -f "$RAW_DMON"
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP

# ============================================================
# Your actual workload goes here
# ============================================================
# Run the job script passed as the first argument, e.g.:
#   sbatch map_dcgmi.sh ldm_batch_mnist.sh
if [[ -z "${1:-}" ]]; then
    echo "Error: no job script provided. Usage: $0 <job-script>" >&2
    exit 1
fi

"$1"
echo "Workload finished."

# The trap will stop dmon and produce the final CSV.
