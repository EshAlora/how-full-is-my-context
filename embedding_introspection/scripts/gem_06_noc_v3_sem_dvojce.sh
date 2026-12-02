#!/bin/bash
# Noční běh GEM_V3_DOPLNENI (2. 12. 2026):
# 1) Symetricky opravené dvojče (gem-v3-dvojce-fix-s23: S1 -> S2 -> S3, SEED=23)
# 2) Vlastní model seed 47       (gem-v3-vlastni-s47:   S1 -> S2 -> S3, SEED=47)
# 3) Vlastní model seed 91       (gem-v3-vlastni-s91:   S1 -> S2 -> S3, SEED=91)
# 4) Závěrečné vyhodnocení všech 4 adaptérů (vč. původního slovnik-v3-s3) přes gem_05_eval_vse.py
# Navazuje po hotových stadiích (přeskakuje existující adapter_model.safetensors).
set -e
source ~/blecha-venv/bin/activate
B="/mnt/a/AI revolution/Blecha"
D="$B/jana/introspekce_slovniku"
cd "$B" || exit 1
export HSA_ENABLE_DXG_DETECTION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LOAD_WORKERS=1 FADVISE=1
MOD="$B/modely/google__gemma-4-E4B-it"

spust() { # data_file, out_name, init_adapter("-"=none), seed
  local DF="$1" NM="$2" INIT="$3" SD="$4"
  if [ -s "$B/lora/$NM/adapter_model.safetensors" ]; then
    echo "$(date '+%H:%M:%S')  HOTOVO drive, preskakuji $NM"
    return 0
  fi
  if [ "$INIT" != "-" ]; then export INIT_ADAPTER="$B/lora/$INIT"; else unset INIT_ADAPTER; fi
  echo "$(date '+%H:%M:%S')  START $NM (data=$DF, seed=$SD, init=$INIT)"
  DATA_PATH="$D/$DF" FORMAT=jmena MAXLEN=192 SEED="$SD" HELD=60 EVAL_KRAT=4 LOG_EVERY=50 \
  LR=2e-4 RANK=64 ALPHA=128 CILE=rane \
  python wsl/trenuj_chat.py "$MOD" "$NM" 1
  unset INIT_ADAPTER
}

# 1) Symetricky opravené dvojče (seed 23; S2 6000 -> S3 10000, protože S1 mělo jen 19 položek)
spust "gem_TRENINK_V3_DVOJCE_FIX_S2.jsonl" "gem-v3-dvojce-fix-s23-s2" "-" 23
spust "gem_TRENINK_V3_DVOJCE_FIX_S3.jsonl" "gem-v3-dvojce-fix-s23-s3" "gem-v3-dvojce-fix-s23-s2" 23

# 2) Vlastní model, seed 47
spust "TRENINK_V3_S1.jsonl" "gem-v3-vlastni-s47-s1" "-" 47
spust "TRENINK_V3_S2.jsonl" "gem-v3-vlastni-s47-s2" "gem-v3-vlastni-s47-s1" 47
spust "TRENINK_V3_S3.jsonl" "gem-v3-vlastni-s47-s3" "gem-v3-vlastni-s47-s2" 47

# 3) Vlastní model, seed 91
spust "TRENINK_V3_S1.jsonl" "gem-v3-vlastni-s91-s1" "-" 91
spust "TRENINK_V3_S2.jsonl" "gem-v3-vlastni-s91-s2" "gem-v3-vlastni-s91-s1" 91
spust "TRENINK_V3_S3.jsonl" "gem-v3-vlastni-s91-s3" "gem-v3-vlastni-s91-s2" 91

# 4) Závěrečné vyhodnocení všech 4 adaptérů
echo "$(date '+%H:%M:%S')  START vyhodnoceni gem_05_eval_vse.py"
python "$D/gem_05_eval_vse.py"
echo "$(date '+%H:%M:%S')  GEM_V3_DOPLNENI: VSE HOTOVO"
