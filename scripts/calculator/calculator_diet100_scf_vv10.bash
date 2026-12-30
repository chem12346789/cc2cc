if (( $# > 1 )) || [[ $# -eq 1 && $1 != --refresh ]]; then
    printf 'Usage: %s [--refresh]\n' "$0" >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${SCRIPT_DIR}/__lib__/runtime.sh"

export basis_args="${basis_args:-def2-QZVP(D)}"
# Entries: model:epoch:energy_column (e.g. atom-dft:1000:post_scf_vv10_ene).
export model_load_epoch_pairs=(
    "atom-dft:1000:scf_d3bj_ene:B3LYP"
    # ==================================================
    # "atom-3037335-vv10:2395:scf_d3bj_ene:vv10 scaled seed 0 77"
    # "atom-377224-vv10:2395:scf_d3bj_ene:vv10 seed 0 77"
    # "atom-2770481-vv10:2395:scf_d3bj_ene:post vv10 seed 1 77"
    # "atom-518279-vv10:2395:scf_d3bj_ene:vv10 seed 2 77"
    # "atom-377929-vv10:2395:scf_d3bj_ene:vv10 seed 0 84"
    # "atom-2771196-vv10:2395:scf_d3bj_ene:post vv10 seed 2 84"
    # "atom-378911-vv10:2395:scf_d3bj_ene:vv10 seed 0 91"
    # "atom-486832-vv10:2395:scf_d3bj_ene:post vv10 seed 1 91"
    "atom-3444212-vv10:2395:scf_d3bj_ene:post vv10 seed 0 105"
    "atom-3449770-vv10:2395:scf_d3bj_ene:post vv10 seed 1 105"
    # "atom-3362260-vv10:2395:scf_d3bj_ene:vv10 seed 0 126"
    # ==================================================
    "atom-3011233-vv10:2395:scf_d3bj_ene:zmp_vv10"
    "atom-3010642-vv10:2395:scf_d3bj_ene:dft_scf_vv10"
    "atom-3011040-vv10:2395:scf_d3bj_ene:zmp"
    "atom-3012888-vv10:2395:scf_d3bj_ene:dft_post_vv10"
    "atom-307344-vv10:2395:scf_d3bj_ene:zmp_vv10 rerun"
    "atom-310316-vv10:2395:scf_d3bj_ene:dft_scf_vv10 rerun"
    "atom-568387-vv10:2395:scf_d3bj_ene:zmp rerun"
    "atom-53506-vv10:2395:scf_d3bj_ene:dft_scf_vv10 atom only"
    "atom-3065728-vv10:2395:scf_d3bj_ene:dft_scf_vv10 114"
    "atom-447713-vv10:2395:scf_d3bj_ene:eval-447713-gate-2395"
    "atom-2027805-vv10:2395:scf_d3bj_ene:dft_post_vv10 mol2_add_ex4 seed 1"
)

# find log folder with 4 days old files
find log -type f -mtime +4 -name "*.log" -exec rm -f {} \;
find log -type f -mtime +4 -name "*.err" -exec rm -f {} \;
find log -type f -mtime +4 -name "*.out" -exec rm -f {} \;
# clean up empty folders in log folder
find log -type d -empty -delete

model_width=12
epoch_width=8
dispersion_width=13
note_width=13
for pair in "${model_load_epoch_pairs[@]}"; do
    IFS=: read -r model_load load_epoch energy_column note <<< "$pair"
    model="${model_load#atom-}"
    model="${model%-vv10}"
    ((${#model} > model_width)) && model_width=${#model}
    ((${#load_epoch} > epoch_width)) && epoch_width=${#load_epoch}
    ((${#energy_column} > dispersion_width)) && dispersion_width=${#energy_column}
    ((${#note} > note_width)) && note_width=${#note}
done
header_format="| %-${model_width}s | %${epoch_width}s | %8s | %9s | %-9s | %-9s | %-${dispersion_width}s | %-${note_width}s |\n"
table_format="| %-${model_width}s | %${epoch_width}s | %8.2f | %9s | %-9s | %-9s | %-${dispersion_width}s | %-${note_width}s |\n"
printf "$header_format" 'Model' 'Epoch' 'AI' 'Corrected' 'Processed' 'Converged' 'Dispersion' 'Note'
printf '|'
for width in "$model_width" "$epoch_width" 8 9 9 9 "$dispersion_width" "$note_width"; do
    printf -v separator '%*s' "$((width + 2))" ''
    printf '%s|' "${separator// /-}"
done
printf '\n'
find_messages=()
for pair in "${model_load_epoch_pairs[@]}"; do
    IFS=: read -r model_load load_epoch energy_column note <<< "$pair"
    log_dir="log/basis_${basis_args}/gmtkn-diet100-def2"
    mkdir -p "${log_dir}"
    log_file="${log_dir}/collect_info_${model_load}_${load_epoch}_${energy_column}.log"

    rm -rf validate/*.csv
    find_output=$(find "validate/${basis_args}_${model_load}/${load_epoch}" -maxdepth 1 -type f -exec cp -t validate -- {} + 2>&1)
    if [[ -n "$find_output" ]]; then
        find_messages+=("$find_output")
    fi

    "${PYTHON_BIN}" collect_info.py --model_load "$model_load" --epoch "$load_epoch" --energy_column "$energy_column" --basis "$basis_args" --verbose 0 --frequency 30m --max_checks 0 --data_set gmtkn-diet100-def2 "$@" >"$log_file" 2>&1
    model="${model_load#atom-}"
    model="${model%-vv10}"
    awk -v model="$model" -v epoch="$load_epoch" -v energy_column="$energy_column" -v note="$note" -v table_format="$table_format" '
        /summary/ { summary = $0 }
        /^Converged tests: / { converged = $3 }
        END {
            if (summary != "") {
                $0 = summary
                if (converged == "" || converged == "unavailable") {
                    converged = "NA"
                }
                energy_label = energy_column
                if (energy_column == "scf_d3bj_ene") {
                    energy_label = "d3bj"
                } else if (energy_column == "post_scf_vv10_ene") {
                    energy_label = "post_vv10"
                }
                corrected = NF > 3 ? sprintf("%.2f", $3) : "N/A"
                processed = $NF
                printf table_format, model, epoch, $2, corrected, processed, converged, energy_label, note
            }
        }
    ' "$log_file"
done
if ((${#find_messages[@]})); then
    printf '%s\n' "${find_messages[@]}" >&2
fi
rm -rf validate/*.csv
