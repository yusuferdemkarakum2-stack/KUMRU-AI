#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$ROOT/tools/llama.cpp}"
MERGED_DIR="${MERGED_DIR:-$ROOT/training/output/yusuf-ai-merged}"
OUT_DIR="${OUT_DIR:-$ROOT/training/output/gguf}"
F16_FILE="$OUT_DIR/yusuf-ai-f16.gguf"
Q4_FILE="$OUT_DIR/yusuf-ai-Q4_K_M.gguf"

if [[ ! -d "$MERGED_DIR" ]] || [[ ! -f "$MERGED_DIR/config.json" ]]; then
  echo "Birleştirilmiş model bulunamadı: $MERGED_DIR" >&2
  echo "Önce training/lora/merge_adapter.py çalıştırın." >&2
  exit 1
fi
mkdir -p "$OUT_DIR"
if [[ ! -d "$LLAMA_CPP_DIR/.git" ]]; then
  git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
fi
if [[ ! -f "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" ]]; then
  echo "llama.cpp dönüştürücüsü bulunamadı." >&2
  exit 1
fi
python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$MERGED_DIR" --outfile "$F16_FILE" --outtype f16
cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" -DGGML_NATIVE=OFF
cmake --build "$LLAMA_CPP_DIR/build" --config Release -j2 --target llama-quantize
QUANTIZE="$LLAMA_CPP_DIR/build/bin/llama-quantize"
if [[ ! -x "$QUANTIZE" ]]; then
  echo "llama-quantize bulunamadı: $QUANTIZE" >&2
  exit 1
fi
"$QUANTIZE" "$F16_FILE" "$Q4_FILE" Q4_K_M
if [[ "${KEEP_F16:-0}" != "1" ]]; then
  rm -f "$F16_FILE"
fi
echo "GGUF hazır: $Q4_FILE"
