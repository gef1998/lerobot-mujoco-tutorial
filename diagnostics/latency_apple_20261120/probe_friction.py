import json
from pathlib import Path
import numpy as np
from mujoco_env.y_env_piper import PiperXEnv
env=PiperXEnv('asset/example_scene_piper_x.xml',seed=42)
results=[]
try:
    model,data=env.env.model,env.env.data
    addresses=np.array([model.jnt_dofadr[model.joint(name).id] for name in env.joint_names])
    original=model.dof_frictionloss.copy()
    for friction in [.3,.05,0.]:
        model.dof_frictionloss[addresses]=friction
        for axis in range(3):
            env.reset(42);env.step_env(nstep=1000)
            start=env.env.get_p_body('tcp_link').copy();env.p0=start.copy()
            action=np.zeros(7);action[axis]=.002;env.step(action)
            reached={str(x):None for x in [.2,.5,1.,1.8]}
            first_cycle=None
            for i in range(1,1001):
                env.step_env()
                movement=(env.env.get_p_body('tcp_link')[axis]-start[axis])*1000
                if i==25:first_cycle=float(movement)
                for threshold in reached:
                    if reached[threshold] is None and movement>=float(threshold):reached[threshold]=round(i*model.opt.timestep*1000,1)
            q_actual=env.env.get_qpos_joints(env.joint_names)
            results.append({'frictionloss_Nm':friction,'axis':'XYZ'[axis],'target_mm':2,'ik_error_mm':float(env.ik_position_error*1000),'threshold_mm_to_sim_ms':reached,'first_50ms_sim_movement_mm':first_cycle,'steady_movement_mm':float(movement),'joint_error_rad':(env.q[:6]-q_actual).tolist(),'joint_actuator_torque_Nm':data.qfrc_actuator[addresses].tolist()})
    print('FRICTION_LATENCY_RESULTS',json.dumps(results),flush=True)
    Path('diagnostics/latency_apple_20261120/friction_response.json').write_text(json.dumps(results,indent=2)+'\n')
finally:
    model.dof_frictionloss[:]=original
    env.env.close_viewer()
