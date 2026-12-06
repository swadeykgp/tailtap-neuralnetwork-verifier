#!/usr/bin/env python3
"""Read-only archive integrity audit; no model execution or pickle loading."""
import csv, hashlib, json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'results'/'raw'
METHODS=['Full_IBP','Full_CROWN_IBP','Full_CROWN','Full_alpha_CROWN','TailTap_IBP_to_CROWN_IBP']
KEYS=('property_id','val_index','full_index','filename','crop_y','crop_x','orig_y','orig_x')
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def key(row): return tuple(row[k] for k in KEYS)
report={}
for d in sorted(RAW.glob('reviewer_verifier_comparison_*')):
    proto=json.loads((d/'protocol.json').read_text()); manifest=read(d/'frozen_properties.csv'); m={key(r) for r in manifest}
    sha=hashlib.sha256((ROOT/'models'/'variant_runs'/'V05_base16_tau3.0_lam0.002_IBPbest.pth.tar').read_bytes()).hexdigest()
    assert sha==proto['checkpoint_sha256']
    item={'protocol_epsilon':proto['epsilon'],'checkpoint_hash_matches':True,'manifest_epsilon_counts':dict(Counter(r['epsilon'] for r in manifest)),'manifest_rows':len(manifest),'methods':{}}
    certsets={}
    for method in METHODS:
        rows=read(d/(method+'.csv')); ok=[r for r in rows if r['status']=='ok']; certsets[method]={key(r) for r in ok if r['certified']=='1' or r['certified']=='1.0'}
        mismatch=sum(float(r['epsilon'])!=float(proto['epsilon']) for r in rows)
        item['methods'][method]={'rows':len(rows),'matching_manifest_keys':sum(key(r) in m for r in rows),'completed':len(ok),'certified':len(certsets[method]) if ok else None,'epsilon_counts':dict(Counter(r['epsilon'] for r in rows)),'epsilon_mismatch_rows':mismatch,'total_recorded_time_s':sum(float(r['time_s']) for r in ok if r['time_s']) if ok else None,'peak_delta_mb':max((float(r['peak_delta_mb']) for r in ok if r['peak_delta_mb']),default=None)}
    item['tail_crown_intersection']=len(certsets['Full_CROWN_IBP']&certsets['TailTap_IBP_to_CROWN_IBP']);report[d.name]=item
print(json.dumps(report,indent=2))
