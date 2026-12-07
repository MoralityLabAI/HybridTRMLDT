#!/usr/bin/env bash
# PG12 external development lane; Linux/WSL2, CPU Python dependencies.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1
PARENT=235f9269354a5eb7774cee300160c505d21300c89d1634c6ebf2bcccf8202256
DATA=11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be
URL=https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
stage=${1:?stage: prepare, acquire, smoke, dev}
work=$(realpath -m "${2:?fresh private work directory}")
run="$work/runs/neon_pg12"
verify() {
  for f in SHA256SUMS EXECUTION_SHA256SUMS PG{05,06,07,08,09,10,11,12}_SHA256SUMS; do sha256sum -c "$f"; done
}
if [[ $stage == prepare ]]; then
  bundle=$(realpath "${3:?private PG12 ZIP path}")
  echo "$PARENT  $bundle" | sha256sum -c -
  mkdir "$work"
  python - "$bundle" "$work" <<'PY'
import sys, zipfile
from pathlib import Path
root=Path(sys.argv[2]).resolve()
with zipfile.ZipFile(sys.argv[1]) as z:
    assert z.testzip() is None
    assert all((root/m.filename).resolve().is_relative_to(root) for m in z.infolist())
    z.extractall(root)
PY
  cd "$work"; mkdir -p "$run"
  verify > "$run/manifests.log"
  { python -VV; python -m pip freeze; uname -a; free -m; for f in memory.max memory.current cpu.max; do if [[ -r /sys/fs/cgroup/$f ]]; then echo "$f: $(cat /sys/fs/cgroup/$f)"; fi; done; } > "$run/environment.log"
  python -m pytest -q MCP/vectorbench_gym/test_pilot{04,05,06,07,08,09,10,11,12}.py > "$run/tests.log" 2>&1
  python -m pg12.audit12 > "$run/parent_audit.json"
  cmp "$run/parent_audit.json" pg12/RESULTS.json
  python -m pg12.smoke_mcp --out "$run/mcp_replay" > "$run/mcp.log" 2>&1
  printf 'PASS\n' > "$run/preflight.status"
  exit 0
fi
# Resolve any local archive before switching directories.
local_tar=''; if [[ $stage == acquire && $# -ge 4 ]]; then local_tar=$(realpath "$4"); fi
cd "$work"
[[ $(cat "$run/preflight.status") == PASS ]]
verify > /dev/null
case "$stage" in
  acquire)
    [[ ${3:-} == --license-reviewed ]] || { echo 'Review original license and pass --license-reviewed'; exit 2; }
    mkdir -p datasets; mkdir datasets/neon_scifact_release
    archive=datasets/neon_scifact_release/data.tar.gz
    if [[ -n $local_tar ]]; then cp -- "$local_tar" "$archive"; else curl -fL --connect-timeout 20 --max-time 180 --retry 2 "$URL" -o "$archive" > "$run/download.log" 2>&1; fi
    sha256sum "$archive" > "$run/scifact_archive.sha256"
    echo "$DATA  $archive" | sha256sum -c -
    python - "$archive" <<'PY'
import sys, tarfile, shutil
from pathlib import Path
src=Path('datasets/neon_scifact_release/data'); src.mkdir()
with tarfile.open(sys.argv[1],'r:gz') as t:
    for name in ('corpus.jsonl','claims_dev.jsonl'):
        matches=[m for m in t.getmembers() if m.name.removeprefix('./')=='data/'+name]
        assert len(matches)==1 and matches[0].isfile() and matches[0].size<128*2**20
        with t.extractfile(matches[0]) as f,(src/name).open('xb') as g: shutil.copyfileobj(f,g)
PY
    python -m MCP.vectorbench_gym.pilot12 convert --source datasets/neon_scifact_release/data --out datasets/neon_scifact_dev > "$run/convert.log" 2>&1
    python - "$DATA" <<'PY'
import json,sys
from pathlib import Path
p=Path('datasets/neon_scifact_dev/provenance.json'); old=p.read_bytes(); p.with_name('provenance_converter_original.json').write_bytes(old)
d=json.loads(old);d['archive_sha256']=sys.argv[1];d['archive_checksum_source']='https://huggingface.co/datasets/allenai/scifact/blob/main/dataset_infos.json'
d['license']={'claims_and_evidence':'CC BY 4.0','corpus_abstracts':'ODC-By 1.0','code':'Apache-2.0','source':'https://github.com/allenai/scifact/blob/master/LICENSE.md','discrepancy':'HF card says CC BY-NC 2.0; original-release license separates claims and corpus. Original converter metadata preserved.'}
p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
PY
    ;;
  smoke|dev)
    limit=8
    if [[ $stage == dev ]]; then
      python - "$run" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);a=json.loads((r/'smoke.json').read_text());w=json.loads((r/'smoke.watch.json').read_text())
assert a['status']=='EXTERNAL_DEV_ONLY' and a['queries']==8 and w['status']=='COMPLETE'
assert max(a['peak_rss_mib'],w['peak_rss_mib'])<=0.7*2048, 'profile RAM before full dev'
PY
      limit=0
    fi
    for f in "$run/$stage".{json,watch.json,log,supervisor.log}; do [[ ! -e $f ]]; done
    python pg07/watch.py --log "$run/$stage.log" --receipt "$run/$stage.watch.json" --rss-mib 2048 --seconds 600 -- python -m MCP.vectorbench_gym.pilot12 eval --folder datasets/neon_scifact_dev --out "$run/$stage.json" --limit "$limit" --reps 2 > "$run/$stage.supervisor.log" 2>&1
    ;;
  *) echo 'Unknown stage'; exit 2;;
esac
