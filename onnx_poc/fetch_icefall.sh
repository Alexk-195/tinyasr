#!/usr/bin/env bash
# Fetch the icefall zipformer sources (Apache-2.0, k2-fsa/icefall) into $ONNX_POC_WORK/icefall and apply the two ONNX-export patches.
# Usage: ONNX_POC_WORK=~/tinyasr_onnx_poc ./fetch_icefall.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="${ONNX_POC_WORK:-$here/work}"
mkdir -p "$work/icefall"
base=https://raw.githubusercontent.com/k2-fsa/icefall/master/egs/librispeech/ASR
for f in zipformer.py scaling.py subsampling.py decoder.py joiner.py model.py; do
  curl -sSfL -o "$work/icefall/$f" "$base/zipformer/$f"
done
# encoder_interface.py is a symlink in the icefall repo
curl -sSfL -o "$work/icefall/encoder_interface.py" "$base/transducer_stateless/encoder_interface.py"
python3 "$here/patch_icefall.py" "$work/icefall"
echo "icefall sources in $work/icefall (patched)"
