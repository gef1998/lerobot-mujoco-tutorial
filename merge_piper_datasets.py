"""Merge local PiperX datasets with LeRobot's reindexing/statistics aggregation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np
import pyarrow.parquet as pq
from tutorial_v3 import dataset_robot, open_dataset, repo_id_for
from lerobot.datasets.aggregate import aggregate_datasets


def merge(roots, output):
    roots = [Path(path).resolve() for path in roots]
    output = Path(output).resolve()
    if len(roots) < 2 or len(set(roots)) != len(roots):
        raise ValueError('Provide at least two distinct source datasets')
    if any(output.is_relative_to(root) for root in roots):
        raise ValueError('The merged output must be outside every source dataset')
    if output.exists():
        raise FileExistsError(f'{output} already exists; use a new output directory')
    info = []
    contracts = []
    sources = []
    for root in roots:
        dataset_robot(root, 'piper_x')
        meta = json.loads((root/'meta/info.json').read_text())
        info.append(meta)
        contracts.append(json.loads((root/'integration.json').read_text()))
        metadata_files = list((root/'meta').rglob('*')) + [root/'integration.json']
        sources.append({str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in metadata_files if path.is_file()})
    if any(contract != contracts[0] for contract in contracts[1:]):
        raise ValueError('Source integration contracts differ')
    required = sum(sum(path.stat().st_size for path in root.rglob('*.parquet')) for root in roots)
    parent = output.parent
    if not parent.is_dir():
        raise FileNotFoundError(parent)
    if shutil.disk_usage(parent).free < required + 2*1024**3:
        raise RuntimeError('Insufficient disk space for a separate merged dataset')
    repo = repo_id_for('piper_x')
    aggregate_datasets(repo_ids=[repo]*len(roots), roots=roots, aggr_repo_id=repo,
                       aggr_root=output, concatenate_data=False)
    shutil.copy2(roots[0]/'integration.json', output/'integration.json')
    robot = dataset_robot(output, 'piper_x')
    merged_info = json.loads((output/'meta/info.json').read_text())
    expected_episodes = sum(item['total_episodes'] for item in info)
    expected_frames = sum(item['total_frames'] for item in info)
    assert merged_info['total_episodes'] == expected_episodes
    assert merged_info['total_frames'] == expected_frames
    # Check contiguous, unique global indices and episode lengths in all shards.
    actual_lengths = {}
    indices = []
    for path in sorted((output/'data').rglob('*.parquet')):
        table = pq.read_table(path, columns=['index', 'episode_index'])
        indices.extend(table['index'].to_pylist())
        for episode in table['episode_index'].to_pylist():
            actual_lengths[episode] = actual_lengths.get(episode, 0)+1
    assert sorted(indices) == list(range(expected_frames))
    assert sorted(actual_lengths) == list(range(expected_episodes))
    episode_rows = []
    for path in (output/'meta/episodes').rglob('*.parquet'):
        episode_rows.extend(pq.read_table(path).to_pylist())
    assert len(episode_rows) == expected_episodes
    next_index = 0
    for episode in sorted(episode_rows, key=lambda item: item['episode_index']):
        length = actual_lengths[episode['episode_index']]
        assert episode['length'] == length
        assert episode['dataset_from_index'] == next_index
        assert episode['dataset_to_index'] == next_index+length
        next_index += length
    assert next_index == expected_frames
    merged = open_dataset(repo, root=output)
    episode_offset = frame_offset = 0
    comparisons = 0
    mapping = []
    for root, meta, fingerprint in zip(roots, info, sources, strict=True):
        dataset = open_dataset(repo, root=root)
        assert len(dataset) == meta['total_frames']
        for index in sorted({0, len(dataset)//2, len(dataset)-1}):
            source_frame, merged_frame = dataset[index], merged[frame_offset+index]
            for key in ['observation.images.agent','observation.images.wrist','observation.state','action','obj_init']:
                np.testing.assert_array_equal(source_frame[key].numpy(), merged_frame[key].numpy())
            assert int(merged_frame['episode_index']) == int(source_frame['episode_index'])+episode_offset
            assert source_frame['task'] == merged_frame['task']
            comparisons += 1
        for name, digest in fingerprint.items():
            assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest
        mapping.append({'root':str(root),'episodes':meta['total_episodes'],
                        'frames':meta['total_frames'],'merged_episode_start':episode_offset,
                        'merged_frame_start':frame_offset})
        episode_offset += meta['total_episodes']
        frame_offset += meta['total_frames']
    report = {'robot':robot,'output':str(output),'total_episodes':expected_episodes,
              'total_frames':expected_frames,'fps':merged_info['fps'],
              'sources':mapping,'exact_frame_comparisons':comparisons,
              'source_metadata_unchanged':True,'episode_boundaries_valid':True}
    (output/'merge_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('MERGED_DATASET_READY',json.dumps(report),flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    merge(args.roots, args.output)
