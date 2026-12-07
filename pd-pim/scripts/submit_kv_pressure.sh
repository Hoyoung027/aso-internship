#!/bin/bash
# Separate allocations with dependencies preserve the experiment order under backfill.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
dependency=()
for index in {0..11}; do
    job=$(sbatch --parsable "${dependency[@]}" --array="$index" "$script_dir/decode_kv_pressure.sbatch" live)
    job_id=${job%%;*}
    echo "index=$index job=$job_id"
    dependency=(--dependency="afterany:$job_id")
done
