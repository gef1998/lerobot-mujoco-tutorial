import json
from pathlib import Path
import numpy as np
from tutorial_v3 import make_env
env=make_env(robot='piper_x',seed=0)
bias=env.env.model.actuator_biasprm.copy()
results=[]
try:
    for damping in (5.,8.):
        env.env.model.actuator_biasprm[:]=bias
        env.env.model.actuator_biasprm[:3,2]=-damping
        for amplitude in (.0035,.007,.02):
            for axis in range(3):
                env.reset(0)
                start=env.env.get_p_body('tcp_link').copy()
                move=np.zeros(3);move[axis]=amplitude
                env.step(np.r_[move,np.zeros(4)])
                trajectory=[]
                for tick in range(500):
                    env.step_env()
                    trajectory.append(float(env.env.get_p_body('tcp_link')[axis]-start[axis]))
                steady=trajectory[-1]
                def threshold(value):
                    return next(((i+1)*2 for i,x in enumerate(trajectory) if x>=value),None)
                results.append({'damping':damping,'axis':['x','y','z'][axis],
                    'requested_step_mm':amplitude*1000,'final_step_mm':steady*1000,
                    'time_to_0p5mm_sim_ms':threshold(.0005),
                    't10_sim_ms':threshold(.1*steady),'t90_sim_ms':threshold(.9*steady),
                    'overshoot_mm':(max(trajectory)-steady)*1000})
    Path('/tmp/piper_response_ab_20261112.json').write_text(json.dumps(results,indent=2))
    print('RESPONSE_AB',json.dumps(results),flush=True)
finally:
    env.env.model.actuator_biasprm[:]=bias
    env.env.close_viewer()

