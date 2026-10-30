#!/bin/bash
# generate_score_valid.sh
# Clone *_qto_test_{target,full}.sh into score/valid/{target,full} with
# --reranker score, --do_valid, and grid over --wp/--wn.

set -euo pipefail

ROOT="score-jobs"
DATASETS=(fb15k237 hetionet nell995)
MODES=(target full)
WPS=(0.25 0.5 1.0)
WNS=(0.25 0.5 1.0)

for ds in "${DATASETS[@]}"; do
  for mode in "${MODES[@]}"; do
    src="${ROOT}/${ds}/qto/${ds}_qto_test_${mode}.sh"
    outdir="${ROOT}/${ds}/score/valid/${mode}"
    mkdir -p "$outdir"

    if [[ ! -f "$src" ]]; then
      echo "Missing source script: $src" >&2
      exit 1
    fi

    for wp in "${WPS[@]}"; do
      for wn in "${WNS[@]}"; do
        dst="${outdir}/${ds}_score_test_${mode}_wp${wp}_wn${wn}.sh"
        tmp="$(mktemp)"

        # Transform:
        # - job-name -> ${ds}_score_valid_${mode}_wp${wp}_wn${wn}
        # - --reranker default -> --reranker score
        # - --do_test -> --do_valid
        # - insert --wp/--wn after --do_valid
        # - notes: "QTO ..." -> "SCORE ...", append wp/wn
        awk -v ds="$ds" -v mode="$mode" -v wp="$wp" -v wn="$wn" '
          BEGIN{ inserted=0 }
          # Update SBATCH job name
          /^#SBATCH[[:space:]]+--job-name=/ {
            print "#SBATCH --job-name=" ds "_score_valid_" mode "_wp" wp "_wn" wn
            next
          }
          # Reranker
          /--reranker[[:space:]]+default/ {
            sub(/--reranker[[:space:]]+default/, "--reranker score")
          }
          # do_test -> do_valid and insert wp/wn after
          {
            if ($0 ~ /--do_test([[:space:]]|$)/) {
              sub(/--do_test/, "--do_valid")
              print
              print "--wp " wp " \\"
              print "--wn " wn " \\"
              inserted=1
              next
            }
          }
          # Notes
          /--notes[[:space:]]*"/ {
            gsub(/QTO[[:space:]]+/, "SCORE ")
            sub(/"$/, " wp=" wp " wn=" wn "\"")
          }
          { print }
        ' "$src" > "$tmp"

        # Fallback in case source already had --do_valid but we didn’t inject wp/wn
        if ! grep -qE '^\s*--wp\s+' "$tmp"; then
          awk -v wp="$wp" -v wn="$wn" '
            inserted=0
            {
              if (!inserted && $0 ~ /^\s*--do_valid(\s|$)/) {
                print
                print "--wp " wp " \\"
                print "--wn " wn " \\"
                inserted=1
                next
              }
              print
            }
          ' "$tmp" > "${tmp}.fix" && mv "${tmp}.fix" "$tmp"
        fi

        mv "$tmp" "$dst"
        chmod +x "$dst"
        echo "Created: $dst"
      done
    done
  done
done

echo "All SCORE valid scripts generated."

