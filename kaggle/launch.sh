#!/usr/bin/env bash
# Inkling Keys on free Kaggle GPUs (T4 x2). Usage: kaggle/launch.sh push | kernel (re-push code only) | adapter (upload LoRA for studio) | status | logs [n] | fetch
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"; B="$R/kaggle/build"
U="$(python3 -I -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/credentials.json')))['username'])")"
DS="inkling-keys-data"; KN="inkling-keys"
case "${1:-status}" in
push)
  rm -rf "$B"; mkdir -p "$B/ds" "$B/k"
  cp "$R/data/${HINTS:-train_h}.json" "$B/ds/train.json"; cp "$R/data/${HINTS_TEST:-test_h}.json" "$B/ds/test.json"; cp "$R/kaggle/cfg.json" "$R/kaggle/nf4experts.py" "$B/ds/"
  echo "{\"title\":\"$DS\",\"id\":\"$U/$DS\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > "$B/ds/dataset-metadata.json"
  if kaggle datasets files "$U/$DS" --csv 2>/dev/null | grep -q 'cfg.json'; then
    kaggle datasets version -p "$B/ds" -m "inputs"
  else kaggle datasets create -p "$B/ds"; fi
  for i in $(seq 1 40); do kaggle datasets status "$U/$DS" 2>/dev/null | grep -qi ready && break; sleep 15; done
  "$0" kernel ;;
kernel)
  mkdir -p "$B/k"; cp "$R/kaggle/entry.py" "$B/k/entry.py"
  cat > "$B/k/kernel-metadata.json" <<J
{"id":"$U/$KN","title":"$KN","code_file":"entry.py","language":"python","kernel_type":"script",
 "is_private":true,"enable_gpu":true,"enable_internet":true,"machine_shape":"NvidiaTeslaT4",
 "dataset_sources":["$U/$DS","$U/inkling-keys-adapter"],"competition_sources":[],"kernel_sources":[],"model_sources":[]}
J
  out=$(kaggle kernels push -p "$B/k" 2>&1) || { echo "$out" >&2; exit 1; }
  echo "$out"; grep -iq 'error' <<< "$out" && exit 1 || true ;;
adapter)  # upload the trained LoRA adapter for studio inference (kaggle/infer.py)
  A="$R/kaggle/build/adapter"; rm -rf "$A"; mkdir -p "$A"; cp "$R"/kaggle/out/out/adapter/adapter_* "$A/"
  echo "{\"title\":\"inkling-keys-adapter\",\"id\":\"$U/inkling-keys-adapter\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > "$A/dataset-metadata.json"
  if kaggle datasets files "$U/inkling-keys-adapter" --csv 2>/dev/null | grep -q 'adapter_config'; then
    kaggle datasets version -p "$A" -m "adapter"
  else kaggle datasets create -p "$A"; fi ;;
status) kaggle kernels status "$U/$KN" ;;
logs) kaggle kernels logs "$U/$KN" 2>&1 | python3 -I -c "
import sys,json
t=sys.stdin.read()
try: print(''.join(x.get('data','') for x in json.loads(t[t.index('['):])))
except Exception: print(t)" | tail -n "${2:-40}" ;;
fetch) rm -rf "$R/kaggle/out"; mkdir -p "$R/kaggle/out"; kaggle kernels output "$U/$KN" -p "$R/kaggle/out" ;;
esac
