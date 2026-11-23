import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
import tutorial_v3 as t

torch.set_num_threads(1)
cv2.setNumThreads(1)
out=Path('diagnostics/act_grasp_failure_20261120');out.mkdir(exist_ok=True)
checkpoint=Path('ckpt/act_piper_x_100ep_run01')
root=Path('demo_data_piper_x_100ep')
t.dataset_robot(root,'piper_x');t.validate_checkpoint(checkpoint,'piper_x')
model=t.ACTPolicy.from_pretrained(str(checkpoint)).to('cuda').eval()
pre,post=t.make_pre_post_processors(model.config,pretrained_path=str(checkpoint),preprocessor_overrides={'device_processor':{'device':'cuda'}})
ds=t.open_dataset(t.repo_id_for('piper_x'),root=root)
print('FIRST_DATA_STATE',ds[0]['observation.state'].tolist(),flush=True)
print('FIRST_DATA_ACTION',ds[0]['action'].tolist(),flush=True)
env=t.make_env(robot='piper_x',action_type='joint_angle',seed=42)
env.show_side_view=False
try:
    print('RESET_STATE',env.get_ee_pose().tolist(),flush=True)
    summary=[]
    for label,seed,layout,friction,n_steps in [
        ('seed1001_canonical_plus',1001,None,.3,10),
        ('seed1001_canonical_minus',1001,None,.3,10),
    ]:
        env.reset(seed)
        if layout is not None:
            obj=np.asarray(ds[layout]['obj_init']).reshape(-1,3)
            env.set_obj_pose(*obj);env.step_env(nstep=200)
        m,d=env.env.model,env.env.data
        for name in env.joint_names:m.dof_frictionloss[m.jnt_dofadr[m.joint(name).id]]=friction
        model.config.n_action_steps=n_steps;model.reset()
        initial_apple=env.env.get_p_body(env.OBJECT_BODY).copy()
        rows=[];success_run=0;max_stable=0
        for i in range(600):
            agent,wrist=env.grab_image();state=env.get_ee_pose()
            for column in [3,5]:
                if 'canonical_plus' in label and state[column]<0:state[column]+=2*np.pi
                if 'canonical_minus' in label and state[column]>0:state[column]-=2*np.pi
            frame={'observation.state':torch.from_numpy(state).unsqueeze(0),'task':[env.TASK_DESCRIPTION]}
            for key,role in t.camera_roles(list(model.config.image_features),'piper_x').items():
                rgb={'agent':agent,'wrist':wrist}[role]
                frame[key]=torch.from_numpy(t.observation_image(rgb)).permute(2,0,1).float().div(255).unsqueeze(0)
            with torch.inference_mode():
                if 'lookahead4' in label:
                    a=post(model.predict_action_chunk(pre(frame)))[0,4].cpu().numpy()
                else:a=post(model.select_action(pre(frame)))[0].cpu().numpy()
            actual_q=env.env.get_qpos_joints(env.joint_names)
            env.step(a);env.step_env(nstep=25)
            tcp=env.env.get_p_body('tcp_link').copy();apple=env.env.get_p_body(env.OBJECT_BODY).copy()
            success_run=success_run+1 if env.check_success() else 0;max_stable=max(max_stable,success_run)
            rows.append({'step':i,'tcp':tcp.tolist(),'state':state.tolist(),'action':a.tolist(),'q_error':(a[:6]-actual_q).tolist(),'apple':apple.tolist(),'gripper_q':env.env.get_qpos_joint('gripper_joint1').tolist(),'xy_error':float(np.linalg.norm(tcp[:2]-apple[:2]))})
            if i in [0,99,299,599]:
                cv2.imwrite(str(out/f'{label}_{i:03d}_wrist.png'),cv2.cvtColor(wrist,cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(out/f'{label}_{i:03d}_agent.png'),cv2.cvtColor(agent,cv2.COLOR_RGB2BGR))
        tcp=np.array([r['tcp'] for r in rows]);actions=np.array([r['action'] for r in rows]);apples=np.array([r['apple'] for r in rows])
        report={'label':label,'seed':seed,'layout_index':layout,'min_tcp_z':float(tcp[:,2].min()),'final_tcp':tcp[-1].tolist(),'min_xy_error':min(r['xy_error'] for r in rows),'gripper_min':float(actions[:,6].min()),'gripper_max':float(actions[:,6].max()),'gripper_final':float(actions[-1,6]),'max_apple_lift':float(apples[:,2].max()-initial_apple[2]),'stable_success_frames':max_stable}
        summary.append(report)
        (out/f'{label}.json').write_text(json.dumps(rows)+'\n')
        (out/'summary_angles.json').write_text(json.dumps(summary,indent=2)+'\n')
        print('GRASP_POLICY_DIAG',json.dumps(report),flush=True)
finally:env.env.close_viewer()
