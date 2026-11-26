#!/bin/bash
# Odhad kontextu: (1) měření základu + sonda, (2) učení 12B (s23, 1 průchod, FORMAT=jmena, MAXLEN 4096), (3) měření naučeného.
B="/mnt/a/AI revolution/Blecha"; D="$B/kontext_odhad"; cd "$B" || exit 1
MOD="/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-12B"; JM="kontext-odhad-12b-s23"
[ -s "$D/MERENI_zaklad.json" ] || python "$D/k02_mereni.py" zaklad || exit 1
grep -q "gemma-12b-zaklad" "$D/lokal.jsonl" 2>/dev/null || python "$D/k05_ada_protokol.py" zaklad || exit 1
if [ ! -s "$B/lora/$JM/adapter_model.safetensors" ]; then
  R=""; [ -d "$B/lora/$JM/checkpointy" ] && ls "$B/lora/$JM/checkpointy" | grep -q checkpoint- && R=1
  RESUME=$R SEED=23 DATA_PATH="$D/TRENINK_KRATKE.jsonl" FORMAT=jmena MAXLEN=2304 EVAL_KRAT=2 LOG_EVERY=10 python wsl/trenuj_chat.py "$MOD" "$JM" 1 || exit 1
  [ -s "$B/lora/$JM/adapter_model.safetensors" ] || exit 1
fi
[ -s "$D/MERENI_$JM.json" ] || python "$D/k02_mereni.py" "$JM" || exit 1
grep -q "gemma-12b-uceni" "$D/lokal.jsonl" 2>/dev/null || python "$D/k05_ada_protokol.py" "$JM" || exit 1
echo "VŠE HOTOVO"
