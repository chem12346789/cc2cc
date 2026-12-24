if (( $# > 1 )) || [[ $# -eq 1 && $1 != --refresh ]]; then
    printf 'Usage: %s [--refresh]\n' "$0" >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${SCRIPT_DIR}/__lib__/runtime.sh"

export basis_args="${basis_args:-def2-QZVP(D)}"

# Entries: model:epoch:energy_column:note.
export model_load_epoch_pairs=(
    ":-1:b3lyp_ene:B3LYP"
    "atom-3012888-vv10:2395:scf_d3bj_ene:dft_post_vv10"
    # "atom-dft:1000:scf_d3bj_ene:B3LYP"
    # "atom-82794:10005:scf_d3bj_ene:SCF"
    # "atom-3259973:2395:scf_d3bj_ene:SCF"
)

# export model_load_list=("atom-97269")
# export model_load_list=("atom-1207531")
# export basis_args="def2-QZVPPD"

# export model_load_list=("atom")
# export basis_args="def2-QZVP"

# export model_load_list=("atom-1205822")
# export basis_args="def2-TZVPPD"

find log -type f -mtime +4 \( -name "*.log" -o -name "*.err" -o -name "*.out" \) -exec rm -f {} \;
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
    log_dir="log/basis_${basis_args}/gmtkn-def2"
    mkdir -p "${log_dir}"
    energy_column="${energy_column:-scf_d3bj_ene}"
    note="${note:-}"
    log_file="${log_dir}/collect_info_${model_load}_${load_epoch}_${energy_column}.log"

    rm -rf validate/*.csv
    find_output=$(find "validate/${basis_args}_${model_load}/${load_epoch}" -maxdepth 1 -type f -exec cp -t validate -- {} + 2>&1)
    if [[ -n "$find_output" ]]; then
        find_messages+=("$find_output")
    fi

    if ! "${PYTHON_BIN}" collect_info.py --model_load "$model_load" --epoch "$load_epoch" --energy_column "$energy_column" --basis "$basis_args" --verbose 0 --frequency 30m --max_checks 0 --data_set gmtkn-def2 "$@" >"$log_file" 2>&1; then
        printf 'Collection failed; see %s\n' "$log_file" >&2
        exit 1
    fi
    model="${model_load#atom-}"
    model="${model%-vv10}"
    # GMTKN55 includes reference columns before AI and AI(BJ).
    awk -v model="$model" -v epoch="$load_epoch" -v energy_column="$energy_column" -v note="$note" -v table_format="$table_format" -v log_file="$log_file" '
        BEGIN {
            benchmark = (model == "")
            base_header = benchmark ? "B3LYP" : "AI"
            corrected_header = energy_column
            if (benchmark) {
                model = "B3LYP"
                corrected_header = "B3LYP(BJ)"
            }
            if (energy_column == "scf_d3bj_ene") corrected_header = "AI(BJ)"
            else if (energy_column == "scf_ene") corrected_header = "AI"
            else if (energy_column == "modified_ai_d3bj") corrected_header = "AI(M"
        }
        /^Saving excel backup files with timestamp:/ { finished = 1 }
        !finished && $NF == "Processed" {
            ai_field = corrected_field = truncated = 0
            for (i = 1; i <= NF; i++) {
                if ($i == base_header) ai_field = i + 1
                if ($i == corrected_header) corrected_field = i + 1
                if ($i == "...") truncated = 1
            }
        }
        !finished && $1 == "summary" && ai_field && (corrected_field || benchmark) && !truncated {
            ai = $(ai_field)
            corrected = corrected_field ? sprintf("%.2f", $(corrected_field)) : "N/A"
            processed = $NF
        }
        /^Converged tests: / { converged = $3 }
        END {
            if (ai != "" && corrected != "") {
                if (converged == "" || converged == "unavailable") {
                    converged = "NA"
                }
                energy_label = energy_column
                if (energy_column == "scf_d3bj_ene") {
                    energy_label = "d3bj"
                } else if (energy_column == "post_scf_vv10_ene") {
                    energy_label = "post_vv10"
                }
                printf table_format, model, epoch, ai, corrected, processed, converged, energy_label, note
            } else {
                printf "No complete summary found for %s epoch %s; see %s\n", model, epoch, log_file > "/dev/stderr"
                exit 1
            }
        }
    ' "$log_file" || exit 1
done
if ((${#find_messages[@]})); then
    printf '%s\n' "${find_messages[@]}" >&2
fi
rm -rf validate/*.csv
