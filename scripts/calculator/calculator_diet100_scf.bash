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
    "atom-82794:1115:scf_d3bj_ene:best before"
    "atom-82794:2395:scf_d3bj_ene:best before"
    "atom-82794:4940:scf_d3bj_ene:best before"
    "atom-82794:10005:scf_d3bj_ene:best before"
    # ==================================================
    "atom-2725898:2395:scf_d3bj_ene:vv10 seed 1 73"
    "atom-3037335:2395:scf_d3bj_ene:vv10 scaled seed 0 77"
    "atom-377224:2395:scf_d3bj_ene:vv10 seed 0 77"
    "atom-2770481:2395:scf_d3bj_ene:post vv10 seed 1 77"
    "atom-518279:2395:scf_d3bj_ene:vv10 seed 2 77"
    "atom-377929:2395:scf_d3bj_ene:vv10 seed 0 84"
    "atom-2771196:2395:scf_d3bj_ene:post vv10 seed 2 84"
    "atom-378911:2395:scf_d3bj_ene:vv10 seed 0 91"
    "atom-486832:2395:scf_d3bj_ene:post vv10 seed 1 91"
    "atom-3444212:2395:scf_d3bj_ene:post vv10 seed 0 105"
    "atom-3449770:2395:scf_d3bj_ene:post vv10 seed 1 105"
    "atom-3362260:2395:scf_d3bj_ene:vv10 seed 0 126"
    # "atom-2751839:2395:scf_d3bj_ene:zmp"
    # ==================================================
    # "atom-3259973:2395:scf_d3bj_ene:vv10"
    # "atom-3259973:2395:post_scf_vv10_ene:vv10"
    # "atom-3259973-vv10:2395:scf_d3bj_ene:vv10"
    # "atom-3259973-post-b3lyp:2395:scf_d3bj_ene:post B3LYP"
    # "atom-3259973-post-b3lyp-nl:2395:scf_d3bj_ene:post vv10"
    # "atom-3259973-post-b3lyp-vv10:2395:scf_d3bj_ene:post VV10"
    # "atom-4153332:4955:scf_d3bj_ene:SCF"
    # "atom-4153332-post-b3lyp:4955:scf_d3bj_ene:post B3LYP"
    # "atom-4153332-post-b3lyp-nl:4955:scf_d3bj_ene:post B3LYP vv10"
    # # "atom-4153332-post-b3lyp-vv10:4955:scf_d3bj_ene:post B3LYP VV10"
    # ==================================================
    # "atom-35580:2395:scf_d3bj_ene:SCF"
    # "atom-35580:4955:scf_d3bj_ene:SCF"
    # "atom-35580:10075:scf_d3bj_ene:SCF"
    # ==================================================
    # "atom-1279985:2395:scf_d3bj_ene:SCF"
    # "atom-1279985-post-b3lyp:2395:scf_d3bj_ene:post B3LYP"
    # "atom-1279985:4955:scf_d3bj_ene:SCF"
    # "atom-1279985-post-b3lyp:4955:scf_d3bj_ene:post B3LYP"
    # "atom-1278887:2395:scf_d3bj_ene:SCF"
    # "atom-1278887-post-b3lyp:2395:scf_d3bj_ene:post B3LYP"
    # "atom-1278887:4955:scf_d3bj_ene:SCF"
    # "atom-1278887-post-b3lyp:4955:scf_d3bj_ene:post B3LYP"
    # ==================================================
)

# find log folder with 4 days old files
find log -type f -mtime +4 -name "*.log" -exec rm -f {} \;
find log -type f -mtime +4 -name "*.err" -exec rm -f {} \;
find log -type f -mtime +4 -name "*.out" -exec rm -f {} \;
# clean up empty folders in log folder
find log -type d -empty -delete

header_format='| %-12s | %8s | %8s | %9s | %-9s | %-9s | %-13s | %-13s |\n'
table_format='| %-12s | %8s | %8.2f | %9s | %-9s | %-9s | %-13s | %-13s |\n'
printf "$header_format" 'Model' 'Epoch' 'AI' 'Corrected' 'Processed' 'Converged' 'Dispersion' 'Note'
printf '%s\n' '|--------------|----------|----------|-----------|-----------|-----------|---------------|---------------|'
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
    awk -v model="${model_load#atom-}" -v epoch="$load_epoch" -v energy_column="$energy_column" -v note="$note" -v table_format="$table_format" '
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
