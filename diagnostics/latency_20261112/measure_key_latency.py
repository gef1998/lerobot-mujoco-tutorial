import time,json
from pathlib import Path
import numpy as np
import glfw
from tutorial_v3 import make_env
env=make_env(robot='piper_x',seed=0)
viewer=env.env.viewer
poll_original=viewer._poll_events
index=0
event=None
samples=[]
def poll():
    poll_original()
    viewer._key_pressed_set=set()
    viewer._key_repeated_set=set()
    if index%30 in (5,6):
        viewer._key_repeated_set={glfw.KEY_D}
        if event.get('sampled_at') is None:
            event['sampled_at']=time.perf_counter()
            event['p']=env.env.get_p_body('tcp_link').copy()
viewer._poll_events=poll
def finish_event():
    if event and 'visible_at' in event:
        start=event['sampled_at']
        samples.append({key:(value-start)*1000 for key,value in event.items() if key.endswith('_at') and key!='sampled_at'})
try:
    next_tick=time.perf_counter()
    starts=[]
    for index in range(330):
        if index%30==0:
            finish_event()
            event={'sampled_at':None}
        start=time.perf_counter()
        starts.append(start)
        for _ in range(25):env.step_env()
        if event.get('sampled_at') is not None and 'physics_at' not in event and np.linalg.norm(env.env.get_p_body('tcp_link')-event['p'])>1e-5:
            event['physics_at']=time.perf_counter()
        action,_=env.teleop_robot()
        active=event.get('sampled_at') is not None and np.any(action[:6])
        if active and 'consumed_at' not in event:event['consumed_at']=time.perf_counter()
        agent,wrist=env.grab_image()
        env.step(action)
        if active and 'command_at' not in event:event['command_at']=time.perf_counter()
        visible=event.get('sampled_at') is not None and np.linalg.norm(env.env.get_p_body('tcp_link')-event['p'])>1e-5
        env.render(teleop=True)
        if visible and 'visible_at' not in event:event['visible_at']=time.perf_counter()
        next_tick+=.05
        delay=next_tick-time.perf_counter()
        if delay>0:time.sleep(delay)
        else:next_tick=time.perf_counter()
    finish_event()
    result={'samples':samples,'sample_count':len(samples),'scenario':'private Xvfb; 20Hz; two-tick D key every 1.5 seconds',
            'summary':{},'cycle_mean_ms':float(np.mean(np.diff(starts))*1000)}
    for key in samples[0]:
        values=[sample[key] for sample in samples]
        result['summary'][key]={'mean_ms':float(np.mean(values)),'p50_ms':float(np.median(values)),
                               'p95_ms':float(np.percentile(values,95)),'min_ms':min(values),'max_ms':max(values)}
    Path('/tmp/piper_key_latency_repeat_20261112.json').write_text(json.dumps(result,indent=2))
    print('KEY_LATENCY_REPEAT',json.dumps(result),flush=True)
finally:
    viewer._poll_events=poll_original
    env.env.close_viewer()

