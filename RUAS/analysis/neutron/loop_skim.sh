#!/bin/bash
# Skim every edm4hep ROOT file under a directory with pipeline/00_skim.py, one process per file.
#
#   ./loop_skim.sh --search-dir wsi/ --output-dir skimmed/ [--jobs 4] [--force]
#
#   output : <output-dir>/<name>.edm4hep_skimmed.root   (trees 'truth' and 'zdc')
#   logs   : <output-dir>/logs/<name>.log, failed files listed in <output-dir>/logs/FAILED.txt
#   - files whose output already exists are skipped (rerun after an interruption); --force redoes them
#   - each file is written to <output-dir>/.tmp_<name>/ first and moved when complete,
#     so an interrupted job never leaves a broken file that would be skipped later
#   - python: $PYTHON if set, else 'python' (e.g. after 'conda activate gnn_env')
#
# Note: the skim keeps only generatorStatus==1 particles, so Lambda/pi0 decay products are lost.
#       Use the raw files for Lambda (loop_root2parquet.sh reads raw files directly).

usage() {
    echo "Usage: $0 --search-dir DIR --output-dir DIR [--jobs N] [--force]"
    exit 1
}

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python}
search_dir=""
output_dir=""
jobs_max=1
force=0

# parse arguments
while [ $# -gt 0 ]; do
    case "$1" in
        --search-dir) search_dir="$2"; shift 2 ;;
        --output-dir) output_dir="$2"; shift 2 ;;
        --jobs)       jobs_max="$2"; shift 2 ;;
        --force)      force=1; shift ;;
        *)            usage ;;
    esac
done
[ -z "$search_dir" ] || [ -z "$output_dir" ] && usage
[ -d "$search_dir" ] || { echo "No such directory: $search_dir"; exit 1; }

# create directory if not exist
mkdir -p "$output_dir/logs"
rm -f "$output_dir/logs/FAILED.txt"

wait_for_slot() {
    while [ "$(jobs -rp | wc -l)" -ge "$jobs_max" ]; do sleep 1; done
}

skim_one() {
    local input_file="$1" base="$2" out="$3"
    local tmp="$output_dir/.tmp_$base"
    mkdir -p "$tmp"
    if "$PYTHON" "$SCRIPT_DIR/pipeline/00_skim.py" --input "$input_file" --output "$tmp" > "$output_dir/logs/$base.log" 2>&1 \
       && mv "$tmp/${base}_skimmed.root" "$out"; then
        echo "done: $out"
    else
        echo "FAILED: $input_file (see $output_dir/logs/$base.log)"
        echo "$input_file" >> "$output_dir/logs/FAILED.txt"
    fi
    rm -rf "$tmp"
}

n_run=0
n_skip=0
while IFS= read -r -d '' input_file; do
    base=$(basename "$input_file" .root)
    out="$output_dir/${base}_skimmed.root"
    if [ -f "$out" ] && [ "$force" -eq 0 ]; then
        n_skip=$((n_skip + 1))
        continue
    fi
    wait_for_slot
    echo "Skimming: $input_file -> $out"
    skim_one "$input_file" "$base" "$out" &
    n_run=$((n_run + 1))
done < <(find -L "$search_dir" -type f -name "*edm4hep.root" -print0 | sort -z)
wait

n_fail=0
[ -f "$output_dir/logs/FAILED.txt" ] && n_fail=$(wc -l < "$output_dir/logs/FAILED.txt" | tr -d ' ')
echo "skim: $n_run run, $n_skip skipped (output exists), $n_fail failed"
[ "$n_fail" -eq 0 ]
