#!/usr/bin/env bash
# Use the active Isaac Lab Python. This launcher never sources the mjlab environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
py="${T1_PLANC_PYTHON:-python3}"
store="${T1_PLANC_HOME:-$HOME/.local/share/toy-planc-ppo}"
export T1_ROM_DIR="${T1_ROM_DIR:-$store/T1_RoM}"
export T1_ASSET="${T1_ASSET:-$store/T1.usda}"
cmd=${1:-list}
if (( $# )); then shift; fi
case "$cmd" in
    list) exec "$py" -m planc_ppo.tasks ;;
    prepare)
        if (( $# > 1 )); then echo "Expected at most one QYRO_T1_RoM.zip" >&2; exit 2; fi
        if (( $# )); then
            digest=6e947c5cddac0bb627512110703557a411cb80039f68a4e30a5e06d21eac0881
            [[ -f "$1" ]] && [[ "$(sha256sum < "$1" | cut -d' ' -f1)" == "$digest" ]] || {
                echo "Missing or unexpected QYRO_T1_RoM.zip" >&2; exit 2;
            }
            if [[ ! -e "$T1_ROM_DIR" ]]; then
                mkdir -p "$(dirname "$T1_ROM_DIR")"
                temp=$(mktemp -d "$(dirname "$T1_ROM_DIR")/extract.XXXXXXXX")
                trap 'rm -rf -- "$temp"' EXIT
                "$py" -m zipfile -e "$1" "$temp"
                mv -Tn "$temp/T1_RoM" "$T1_ROM_DIR"
            fi
        fi
        (cd "$T1_ROM_DIR" && sha256sum --check SHA256SUMS)
        if [[ -e "$T1_ASSET" ]]; then
            echo "Keeping existing $T1_ASSET. Use a fresh T1_ASSET path to regenerate."
        else
            "$py" -m planc_ppo.asset --output "$T1_ASSET"
        fi
        "$py" -m planc_ppo.model
        echo "T1_ASSET=$T1_ASSET"
        ;;
    test)
        export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
        exec "$py" -m pytest -q -rs tests/test_{feet,force_planner,learning,rom_model,runtime}.py \
            tests/test_planc_{asset,benchmark,course,evaluate,recover,tasks,unique}.py "$@" ;;
    recover) exec "$py" planc_recover.py --asset "$T1_ASSET" "$@" ;;
    train|distill|finetune|course) exec "$py" -m "planc_ppo.$cmd" "$@" ;;
    smoke|evaluate|benchmark) exec "$py" -m "planc_ppo.$cmd" --asset "$T1_ASSET" "$@" ;;
    model|unique|validate_rom) exec "$py" -m "planc_ppo.$cmd" "$@" ;;
    *) echo "See PLANC_PPO.md for supported commands" >&2; exit 2 ;;
esac
