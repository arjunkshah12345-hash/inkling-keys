#!/usr/bin/env bash
# Poll the Kaggle kernel; exit with a summary once training has started (mode=start) or the run ended (mode=end).
cd "$(dirname "$0")/.."; mode=${1:-start}
for i in $(seq 1 23); do
  s=$(kaggle/launch.sh status 2>&1 | grep -oE 'RUNNING|COMPLETE|ERROR|CANCEL[A-Z_]*|QUEUED')
  l=$(kaggle/launch.sh logs 3000 2>&1)
  if grep -qE "Traceback" <<< "$l" || grep -qE "COMPLETE|ERROR|CANCEL" <<< "$s"; then
    echo "$(date +%H:%M) status $s"; grep -E "classifier|base |mid |tuned|gold|pred|Traceback|Error|done" <<< "$l" | tail -40; exit 0; fi
  if [ "$mode" = start ] && grep -qE "step 10 " <<< "$l"; then
    echo "$(date +%H:%M) RUNNING"; grep -E "classifier|base |gold|pred|peak|step " <<< "$l" | tail -14; exit 0; fi
  sleep 300
done
echo "$(date +%H:%M) still $s"; grep -E "step " <<< "$l" | tail -2
