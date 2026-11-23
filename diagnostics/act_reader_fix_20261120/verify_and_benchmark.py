"""Read-only real-data validation and short GPU-0 throughput checks.

The existing GPU-2 training process is not touched. No model checkpoint is saved.
"""
import gc
import importlib.util
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
import tutorial_v3 as tutorial
from lerobot.datasets.dataset_reader import DatasetReader

ROOT = Path('demo_data_piper_x_100ep').resolve()
OUT = Path('diagnostics/act_reader_fix_20261120')
backup = '/home/amax/piperx_backups/act_reader_projection_20261120_173455'
spec = importlib.util.spec_from_file_location('lerobot.datasets.reader_projection_baseline', Path(backup)/'dataset_reader_before.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
original_query = old.DatasetReader._query_hf_dataset
optimized_query = DatasetReader._query_hf_dataset


def check_real_data():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    ds = tutorial.open_dataset(tutorial.repo_id_for('piper_x'), root=ROOT,
                              delta_timestamps={'action': [i/20 for i in range(10)]})
    rows = []
    for path in (ROOT/'meta/episodes').rglob('*.parquet'):
        rows.extend(pq.read_table(path).to_pylist())
    indices = sorted({index for row in rows for index in (row['dataset_from_index'], row['dataset_to_index']-1)})
    base_ms, fast_ms = [], []
    for index in indices:
        with patch.object(DatasetReader, '_query_hf_dataset', original_query):
            start = time.perf_counter();expected = ds[index];base_ms.append((time.perf_counter()-start)*1000)
        start = time.perf_counter();actual = ds[index];fast_ms.append((time.perf_counter()-start)*1000)
        assert expected.keys() == actual.keys()
        for key in expected:
            if isinstance(expected[key], torch.Tensor):
                torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
            else:
                assert expected[key] == actual[key], (index,key)
    torch.set_num_threads(original_threads)
    report = {'exact_samples_equal': len(indices), 'episode_boundaries_covered': len(rows),
              'baseline_mean_sample_ms': float(np.mean(base_ms)),
              'optimized_mean_sample_ms': float(np.mean(fast_ms))}
    print('REAL_DATA_EQUALITY', json.dumps(report), flush=True)
    return report


def train_benchmark(query, label):
    torch.manual_seed(42)
    np.random.seed(42)
    repo = tutorial.repo_id_for('piper_x')
    meta = tutorial.LeRobotDatasetMetadata(repo, root=ROOT)
    features = tutorial.dataset_to_policy_features(meta.features)
    cfg = tutorial.ACTConfig(
        input_features={k:v for k,v in features.items() if k.startswith('observation.')},
        output_features={k:v for k,v in features.items() if v.type is tutorial.FeatureType.ACTION},
        chunk_size=10, n_action_steps=10, device='cuda',
        pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1', push_to_hub=False)
    ds = tutorial.open_dataset(repo, root=ROOT,
        delta_timestamps={'action':[i/meta.fps for i in cfg.action_delta_indices]})
    generator = torch.Generator().manual_seed(42)
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True, num_workers=4,
                                       generator=generator, multiprocessing_context='fork')
    policy = tutorial.ACTPolicy(cfg).to('cuda').train()
    pre, _ = tutorial.make_pre_post_processors(cfg, dataset_stats=meta.stats)
    optimizer = cfg.get_optimizer_preset().build(policy.parameters())
    samples = []
    iterator = None
    try:
        with patch.object(DatasetReader, '_query_hf_dataset', query):
            iterator = iter(loader)
            for index in range(24):
                t0 = time.perf_counter()
                batch = next(iterator)
                t1 = time.perf_counter()
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                loss, _ = policy(pre(batch))
                if not torch.isfinite(loss):raise RuntimeError('Non-finite diagnostic loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(),10)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                end.record()
                torch.cuda.synchronize()
                value = float(loss.detach())
                t2 = time.perf_counter()
                if index >= 4:
                    samples.append({'data_wait_ms':(t1-t0)*1000,
                                    'compute_region_ms':(t2-t1)*1000,
                                    'cuda_interval_ms':begin.elapsed_time(end),
                                    'total_step_ms':(t2-t0)*1000,'loss':value})
        report = {key:float(np.mean([row[key] for row in samples])) for key in samples[0] if key!='loss'}
        report.update({'steps_per_second':1000/report['total_step_ms'],'measured_steps':len(samples),
                       'batch_size':16,'num_workers':4,'chunk_size':10,
                       'last_loss':samples[-1]['loss'],'physical_gpu':0})
        print('TRAIN_THROUGHPUT',label,json.dumps(report),flush=True)
        return report
    finally:
        if iterator is not None:iterator._shutdown_workers()
        del policy, optimizer, loader, iterator, pre
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    results = {'real_data':check_real_data()}
    (OUT/'verification.json').write_text(json.dumps(results,indent=2)+'\n')
    for name, query in [('baseline',original_query),('optimized',optimized_query)]:
        results[name] = train_benchmark(query,name)
        (OUT/'verification.json').write_text(json.dumps(results,indent=2)+'\n')
