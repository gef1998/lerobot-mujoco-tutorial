import json
from pathlib import Path
import numpy as np
from mujoco_env.y_env_piper import PiperXEnv
env=PiperXEnv('asset/example_scene_piper_x.xml',seed=42)
results=[]
try:
    for axis in range(3):
        env.reset(42);env.step_env(nstep=1000)
        start=env.env.get_p_body('tcp_link').copy()
        env.p0=start.copy()
        action=np.zeros(7);action[axis]=.002
        env.step(action)
        reached={str(x):None for x in [.2,.5,1.,1.8]}
        for i in range(1,251):
            env.step_env()
            movement=(env.env.get_p_body('tcp_link')[axis]-start[axis])*1000
            for threshold in reached:
                if reached[threshold] is None and movement>=float(threshold): reached[threshold]=round(i*env.env.model.opt.timestep*1000,1)
        results.append({'axis':'XYZ'[axis],'target_mm':2,'threshold_mm_to_sim_ms':reached,'end_movement_mm':float(movement)})
    print('STEP_RESPONSE',json.dumps(results),flush=True)
    Path('diagnostics/latency_apple_20261120/step_response.json').write_text(json.dumps(results,indent=2)+'\n')
finally:env.env.close_viewer()
