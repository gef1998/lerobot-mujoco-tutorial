import cProfile
import io
import json
from pathlib import Path
import pstats
import time
import types

import numpy as np
import torch
from tutorial_v3 import open_dataset,repo_id_for

torch.set_num_threads(1)
ds=open_dataset(repo_id_for('piper_x'),root=Path('demo_data_piper_x_100ep').resolve(),
                delta_timestamps={'action':[i/20 for i in range(10)]})
r=ds._ensure_reader()
print('ACTION_COLUMN_TYPE',type(r.hf_dataset['action']).__name__,flush=True)
indices=[100,4000,10000,17000,17413,20000,30000,34899]
base_query=r._query_hf_dataset
query_times=[]
def measured(q):
    t=time.perf_counter();value=base_query(q);query_times.append((time.perf_counter()-t)*1000);return value
r._query_hf_dataset=measured
reference=[];baseline=[]
for idx in indices:
    t=time.perf_counter();reference.append(ds[idx]);baseline.append((time.perf_counter()-t)*1000)
profile=cProfile.Profile();profile.enable();ds[15000];profile.disable()
stream=io.StringIO();pstats.Stats(profile,stream=stream).sort_stats('cumulative').print_stats(20)
print('BASELINE_PROFILE\n'+stream.getvalue(),flush=True)

def selected_columns(self, query_indices):
    result={}
    for key, q_idx in query_indices.items():
        if key in self._meta.video_keys:continue
        relative=q_idx if self._absolute_to_relative_idx is None else [self._absolute_to_relative_idx[idx] for idx in q_idx]
        selected=self.hf_dataset.select_columns([key])
        result[key]=torch.stack(selected[relative][key])
    return result
r._query_hf_dataset=types.MethodType(selected_columns,r)
fast=[]
for idx,expected in zip(indices,reference,strict=True):
    t=time.perf_counter();got=ds[idx];fast.append((time.perf_counter()-t)*1000)
    assert got.keys()==expected.keys()
    for key in expected:
        if isinstance(expected[key],torch.Tensor):
            torch.testing.assert_close(got[key],expected[key],rtol=0,atol=0)
        else:assert got[key]==expected[key],key
summary={'indices':indices,'baseline_sample_ms':baseline,'baseline_action_query_ms':query_times[:len(indices)],'selected_columns_sample_ms':fast,'baseline_mean_ms':float(np.mean(baseline)),'selected_columns_mean_ms':float(np.mean(fast)),'exact_samples_equal':len(indices)}
folder=Path('diagnostics/act_training_latency_20261120');folder.mkdir(exist_ok=True)
(folder/'dataset_profile.json').write_text(json.dumps(summary,indent=2)+'\n')
(folder/'dataset_cprofile.txt').write_text(stream.getvalue())
print('DATA_PROFILE',json.dumps(summary),flush=True)
