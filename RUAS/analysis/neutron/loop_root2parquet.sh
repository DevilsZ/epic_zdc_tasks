#!/bin/bash
# Convert every edm4hep ROOT file (raw or skimmed) under a directory to parquet with
# pipeline/01_root2parquet.py, one process per file.
#
#   ./loop_root2parquet.sh --search-dir root/ --output-dir parquet/ [--jobs 4] [--particle lambda] [--force]
#
#   particle, energy and seed are read from the file name:
#     <particle>_..._<energy>GeV_seed_<seed>.edm4hep[_skimmed].root
#     e.g. lambda_20251031_N1000_100GeV_seed_1000.edm4hep.root -> lambda, 100, 1000
#          neutron_..._50_200GeV_seed_2002.edm4hep_skimmed.root -> neutron, 50_200, 2002
#   output : <output-dir>/{truth,parent,zdc[,children]}_<particle>_<energy>_<seed>.parquet
#   logs   : <output-dir>/logs/<name>.log, failed files listed in <output-dir>/logs/FAILED.txt
#   - files whose zdc_*.parquet already exists are skipped; --force redoes them
#   - each file is written to <output-dir>/.tmp_<name>/ first and moved when complete
#   - --particle: only files of this particle (gamma, neutron, lambda, pi0)
#   - skimmed files are not used for lambda / pi0 (the skim removes the decay products)
#   - python: $PYTHON if set, else 'python'

usage() {
    echo "Usage: $0 --search-dir DIR --output-dir DIR [--jobs N] [--particle P] [--force]"
    exit 1
}

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python}
search_dir=""
output_dir=""
jobs_max=1
only_particle=""
force=0

while [ $# -gt 0 ]; do
    case "$1" in
        --search-dir) search_dir="$2"; shift 2 ;;
        --output-dir) output_dir="$2"; shift 2 ;;
        --jobs)       jobs_max="$2"; shift 2 ;;
        --particle)   only_particle="$2"; shift 2 ;;
        --force)      force=1; shift ;;
        *)            usage ;;
    esac
done
[ -z "$search_dir" ] || [ -z "$output_dir" ] && usage
[ -d "$search_dir" ] || { echo "No such directory: $search_dir"; exit 1; }

mkdir -p "$output_dir/logs"
rm -f "$output_dir/logs/FAILED.txt"

wait_for_slot() {
    while [ "$(jobs -rp | wc -l)" -ge "$jobs_max" ]; do sleep 1; done
}

convert_one() {
    local input_file="$1" particle="$2" energy="$3" seed="$4" base="$5"
    local tmp="$output_dir/.tmp_$base"
    mkdir -p "$tmp"
    if "$PYTHON" "$SCRIPT_DIR/pipeline/01_root2parquet.py" --dir "$(dirname "$input_file")" \
            --particle "$particle" --energy "$energy" --pattern "$(basename "$input_file")" \
            --savedir "$tmp" > "$output_dir/logs/$base.log" 2>&1 \
       #&& [ -f "$tmp/zdc_${particle}_${energy}_${seed}.parquet" ] \
       #&& mv "$tmp"/*_"${particle}_${energy}_${seed}".parquet "$output_dir/"; then
       && [ -f "$tmp/zdc_${particle}_${energy}_${seed}.parquet" ] \
       && { [ ! -f "$output_dir/geometry.yaml" ] || cmp -s "$tmp/geometry.yaml" "$output_dir/geometry.yaml" \
            || { echo "geometry differs from $output_dir/geometry.yaml" >> "$output_dir/logs/$base.log"; false; }; } \
       && mv "$tmp"/*_"${particle}_${energy}_${seed}".parquet "$output_dir/" \
       && mv -f "$tmp/geometry.yaml" "$output_dir/"; then
        echo "done: $(basename "$input_file") -> $output_dir/*_${particle}_${energy}_${seed}.parquet"
    else
        echo "FAILED: $input_file (see $output_dir/logs/$base.log)"
        echo "$input_file" >> "$output_dir/logs/FAILED.txt"
    fi
    rm -rf "$tmp"
}

n_run=0
n_skip=0
n_bad=0
while IFS= read -r -d '' input_file; do
    name=$(basename "$input_file")
    base=${name%.root}
    particle=${name%%_*}
    energy=$(echo "$name" | sed -nE 's/.*_([0-9]+(_[0-9]+)?)GeV_seed_.*/\1/p')
    seed=$(echo "$name" | sed -nE 's/.*seed_([0-9]+).*/\1/p')

    case "$particle" in
        gamma|neutron|lambda|pi0) ;;
        *) echo "skip (unknown particle '$particle'): $name"; n_bad=$((n_bad + 1)); continue ;;
    esac
    if [ -z "$energy" ] || [ -z "$seed" ]; then
        echo "skip (no <energy>GeV_seed_<seed> in the name): $name"; n_bad=$((n_bad + 1)); continue
    fi
    [ -n "$only_particle" ] && [ "$particle" != "$only_particle" ] && continue
    case "$particle:$name" in
        lambda:*_skimmed.root|pi0:*_skimmed.root)
            echo "skip (skimmed file has no $particle decay products, use the raw file): $name"
            n_bad=$((n_bad + 1)); continue ;;
    esac

    if [ -f "$output_dir/zdc_${particle}_${energy}_${seed}.parquet" ] && [ "$force" -eq 0 ]; then
        n_skip=$((n_skip + 1))
        continue
    fi
    wait_for_slot
    echo "Converting: $name ($particle, $energy GeV, seed $seed)"
    convert_one "$input_file" "$particle" "$energy" "$seed" "$base" &
    n_run=$((n_run + 1))
done < <(find -L "$search_dir" -type f \( -name "*.edm4hep.root" -o -name "*.edm4hep_skimmed.root" \) -print0 | sort -z)
wait

n_fail=0
[ -f "$output_dir/logs/FAILED.txt" ] && n_fail=$(wc -l < "$output_dir/logs/FAILED.txt" | tr -d ' ')
echo "root2parquet: $n_run run, $n_skip skipped (output exists), $n_bad not usable, $n_fail failed"
[ "$n_fail" -eq 0 ]
