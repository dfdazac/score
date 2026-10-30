#!/bin/bash
# generate_meancosine_valid.sh
# Creates meancosine/valid jobs from *_qto_test_target.sh for each dataset.

set -euo pipefail

ROOT="score-jobs"
DATASETS=(fb15k237 hetionet nell995)
ALPHAS=(0.25 0.5 0.75)
BETAS=(-0.5 0.0 0.5)

for ds in "${DATASETS[@]}"; do
  src="${ROOT}/${ds}/qto/${ds}_qto_test_target.sh"
  outdir="${ROOT}/${ds}/meancosine/valid"
  mkdir -p "$outdir"

  if [[ ! -f "$src" ]]; then
    echo "Missing source script: $src" >&2
    exit 1
  fi

  for a in "${ALPHAS[@]}"; do
    for b in "${BETAS[@]}"; do
      dst="${outdir}/${ds}_meancosine_test_target_${a}_${b}.sh"
      tmp="$(mktemp)"

      # Transform the script:
      # - job-name: ... -> ${ds}_meancosine_valid_a${a}_b${b}
      # - --reranker default -> --reranker cosine_mean
      # - --do_test -> --do_valid
      # - insert --alpha and --beta after the (now) --do_valid line
      # - notes: "QTO ... target" -> "MeanCosine ... target a=${a} b=${b}"

      awk -v a="$a" -v b="$b" -v ds="$ds" '
        BEGIN{ inserted=0 }
        # Update SBATCH job-name
        /^#SBATCH[[:space:]]+--job-name=/ {
          print "#SBATCH --job-name=" ds "_meancosine_valid_a" a "_b" b
          next
        }
        # Replace reranker
        /--reranker[[:space:]]+default/ {
          sub(/--reranker[[:space:]]+default/,"--reranker cosine_mean")
        }
        # Replace do_test -> do_valid and insert alpha/beta after
        {
          if ($0 ~ /--do_test([[:space:]]|$)/) {
            sub(/--do_test/,"--do_valid")
            print
            print "--alpha " a " \\"
            print "--beta " b " \\"
            inserted=1
            next
          }
        }
        # Update notes: QTO ... -> MeanCosine ..., append a/b
        /--notes[[:space:]]*"/ {
          # Replace leading QTO with MeanCosine (case-insensitive-ish)
          gsub(/QTO[[:space:]]+/,"MeanCosine ")
          # Append a/b before closing quote if not already present
          sub(/"$/," a=" a " b=" b "\"")
        }

        { print }
        END{
          if (!inserted) {
            # Fallback: if we didn’t see --do_test, try inserting before --wandb
          }
        }
      ' "$src" > "$tmp"

      # If for some reason the source had --do_valid already (edge case), ensure alpha/beta present:
      if ! grep -qE '^\s*--alpha\s+' "$tmp"; then
        awk -v a="$a" -v b="$b" '
          inserted=0
          {
            if (!inserted && $0 ~ /^\s*--do_valid(\s|$)/) {
              print
              print "--alpha " a " \\"
              print "--beta " b " \\"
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

echo "All meancosine/valid scripts generated."

