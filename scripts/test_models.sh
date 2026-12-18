#!/usr/bin/env bash
# Run from any directory. Each model gets all selected devices in turn.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo 'Usage: bash scripts/test_models.sh {nuscenes|robotcar} DEVICES [MODEL ...]'
    echo 'Models: dav2 daw steps md4all acdepth rosamdepth (default: all six)'
    echo 'Optional environment: WEATHER=night or day, LIMIT=positive integer, RUN_PREFIX=benchmark'
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 2 )); then usage >&2; exit 2; fi
dataset=$1
devices=$2
shift 2
case "$dataset" in
    nuscenes) key=ns ;;
    robotcar) key=rc ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# == 0 )); then set -- dav2 daw steps md4all acdepth rosamdepth; fi
for model in "$@"; do
    case "$model" in
        dav2|daw|steps|md4all|acdepth|rosamdepth) ;;
        *) usage >&2; exit 2 ;;
    esac
done

weather=${WEATHER:-night}
args=(--devices "$devices" --weather "$weather" --metric scale_shift --visualization)
suffix=""
if [[ -n ${LIMIT:-} ]]; then
    [[ $LIMIT =~ ^[1-9][0-9]*$ ]] || { usage >&2; exit 2; }
    args+=(--limit "$LIMIT")
    suffix="_first$LIMIT"
fi
folders=()
for model in "$@"; do
    name="${RUN_PREFIX:-benchmark}_${model}${suffix}"
    echo "Testing $model on $dataset ($weather)"
    python -m basicdepth.test -opt "options/test/$model/$dataset.yaml" "${args[@]}" --name "$name"
    folders+=("results/$name/${key}_$weather")
done
python -m scripts.show_eval_result "${folders[@]}"
