import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import tutorial_v3 as t

torch.set_num_threads(1)
out=Path('diagnostics/act_grasp_failure_20261120')
root=Path('demo_data_piper_x_100ep')
records=[]
for p in (root/'data').rglob('*.parquet'):
    records.extend(pq.read_table(p,columns=['index','episode_index','action']).to_pylist())
records.sort(key=lambda r:r['index'])
ds=t.open_dataset(t.repo_id_for('piper_x'),root=root)
env=t.make_env(robot='piper_x',action_type='joint_angle',seed=42)
try:
    first=ds[0];env.set_obj_pose(*np.asarray(first['obj_init']).reshape(-1,3))
    start=env.env.get_p_body(env.OBJECT_BODY).copy();max_lift=0.;stable=0;peak_stable=0;err=[]
    for r in records:
        if r['episode_index']!=0:break
        expected=ds.hf_dataset.select_columns(['observation.state'])[r['index']]['observation.state'].numpy()
        err.append(float(np.linalg.norm(env.get_ee_pose()[:3]-expected[:3])))
        env.step(np.array(r['action']));env.step_env(nstep=25)
        max_lift=max(max_lift,float(env.env.get_p_body(env.OBJECT_BODY)[2]-start[2]))
        stable=stable+1 if env.check_success() else 0;peak_stable=max(peak_stable,stable)
    replay={'max_apple_lift_m':max_lift,'stable_success_frames':peak_stable,'mean_tcp_replay_error_mm':np.mean(err)*1000,'last_tcp_replay_error_mm':err[-1]*1000}
    print('GT_REPLAY',json.dumps(replay),flush=True)
finally:env.env.close_viewer()

model=t.ACTPolicy.from_pretrained('ckpt/act_piper_x_100ep_run01').to('cuda').eval()
pre,post=t.make_pre_post_processors(model.config,pretrained_path='ckpt/act_piper_x_100ep_run01',preprocessor_overrides={'device_processor':{'device':'cuda'}})
close_indices={}
for r in records:
    if r['action'][6]>.5 and r['episode_index'] not in close_indices:close_indices[r['episode_index']]=r['index']
indices=sorted({i for close in close_indices.values() for i in [max(0,close-5),close,min(len(ds)-1,close+5)]})
rows=[]
for start in range(0,len(indices),16):
    selected=indices[start:start+16];samples=[ds[i] for i in selected]
    frame={key:torch.stack([sample[key] for sample in samples]) for key in model.config.input_features}
    frame['task']=[sample['task'] for sample in samples]
    with torch.inference_mode():pred=post(model.predict_action_chunk(pre(frame)))[:,0].cpu().numpy()
    for i,sample,a in zip(selected,samples,pred):
        rows.append({'index':i,'episode':int(sample['episode_index']),'state':sample['observation.state'].tolist(),'true_action':sample['action'].tolist(),'predicted_action':a.tolist()})
truth=np.array([r['true_action'] for r in rows]);prediction=np.array([r['predicted_action'] for r in rows]);closed=truth[:,6]>.5
report={'samples':len(rows),'close_transitions':len(close_indices),'joint_mae_rad':np.abs(truth[:,:6]-prediction[:,:6]).mean(0).tolist(),'gripper_mae':float(np.abs(truth[:,6]-prediction[:,6]).mean()),'gripper_accuracy_at_half':float(np.mean(closed==(prediction[:,6]>.5))),'true_closed_predicted_gripper_mean':float(prediction[closed,6].mean()),'true_open_predicted_gripper_mean':float(prediction[~closed,6].mean())}
(out/'offline_predictions.json').write_text(json.dumps(rows)+'\n')
(out/'offline_summary.json').write_text(json.dumps({'replay':replay,'offline':report},indent=2)+'\n')
print('OFFLINE_INFERENCE',json.dumps(report),flush=True)
