#!/usr/bin/env bash
# Download the MaxQuant peptide table (CPTAC Study 6, lab 3, conditions A and B)
set -euo pipefail
cd "$(dirname "$0")"
curl -L -o peptides.txt \
  https://raw.githubusercontent.com/statOmics/PDA22GTPB/data/quantification/cptacAvsB_lab3/peptides.txt
echo "Saved data/peptides.txt"
