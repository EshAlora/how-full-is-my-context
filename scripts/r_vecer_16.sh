#!/bin/bash
# Večer 16. 11. (Ashi „pusť to“): (1) odhad kontextu na 12B (měření základu, Adin protokol, učení, měření), (2) rozbor nesouměrnosti pro Lise (perplexita, prior jazyka).
B="/mnt/a/AI revolution/Blecha"; cd "$B" || exit 1
source ~/blecha-venv/bin/activate
export HSA_ENABLE_DXG_DETECTION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LOAD_WORKERS=1 FADVISE=1
bash wsl/beh_hlidany.sh KONTEXT_ODHAD 360 20 3 -- bash kontext_odhad/k03_uc_mer.sh
bash wsl/beh_hlidany.sh NESOUMERNOST 90 20 2 -- python centroid/clora_data/osy_povahy/davka_rodu/g02_nesoumernost_model.py
echo "$(date '+%d.%m. %H:%M:%S')  VECER16: KARTA VOLNÁ" >> lora/_PO_OSOBNIM.log
