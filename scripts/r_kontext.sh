#!/bin/bash
B="/mnt/a/AI revolution/Blecha"; cd "$B" || exit 1
source ~/blecha-venv/bin/activate
export HSA_ENABLE_DXG_DETECTION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LOAD_WORKERS=1 FADVISE=1
bash wsl/beh_hlidany.sh KONTEXT_ODHAD 300 20 3 -- bash kontext_odhad/k03_uc_mer.sh
echo "$(date '+%d.%m. %H:%M:%S')  KONTEXT_ODHAD: KARTA VOLNÁ" >> lora/_PO_OSOBNIM.log
