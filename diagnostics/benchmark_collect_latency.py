"""Benchmark real collect() before/after changes on an isolated Xvfb display.

Run from the repository root with MUJOCO_HEADLESS=0 MUJOCO_GL=egl HF_HUB_OFFLINE=1
and PYTHONPATH=. Uses synthetic keys and temporary diagnostic images only.
"""
import argparse,importlib.util,json,tempfile,time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
import glfw
import tutorial_v3 as current_module
from mujoco_env.y_env_piper import PiperXEnv

p=argparse.ArgumentParser()
p.add_argument('--legacy-source',type=Path)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--frames',type=int,default=330)
p.add_argument('--patterns',nargs='+',choices=['sparse','moving','rotation','limit'],default=['sparse'])
args=p.parse_args()
results={}

def run(module,name,pattern='sparse'):
    make_env=current_module.make_env
    current={}
    frame_metrics=[]
    events=[]
    state={'event':None,'poll':0,'renders':0,'env':None}
    original_create=module.LeRobotDataset.create
    def measure(obj,method,key,callback=None):
        original=getattr(obj,method)
        def wrapped(*a,**kw):
            start=time.perf_counter()
            value=original(*a,**kw)
            current[key]=current.get(key,0)+(time.perf_counter()-start)*1000
            if callback:callback(a,kw,value)
            return value
        setattr(obj,method,wrapped)
        return original
    def finish_event():
        event=state['event']
        if event and 'visible_at' in event:
            sampled=event['sampled_at']
            events.append({key:1000*(value-sampled) for key,value in event.items() if key.endswith('_at') and key!='sampled_at'})
    def factory(*a,**kw):
        with patch.object(PiperXEnv,'VIEWER_SIZE',(1400,1000) if name=='before' else (1120,800)):
            env=make_env(*a,**kw)
        state['env']=env
        viewer=env.env.viewer
        from OpenGL.GL import glGetString,GL_RENDERER
        viewer._main._gl_context.make_current()
        state['gpu']=glGetString(GL_RENDERER).decode()
        original_poll=viewer._poll_events
        def poll():
            original_poll()
            n=state['poll']
            state['poll']+=1
            if n%30==0:
                finish_event()
                state['event']={'sampled_at':None}
            viewer._key_pressed_set=set()
            viewer._key_repeated_set=set()
            selected = None
            if pattern == 'sparse':
                selected = glfw.KEY_D if n%30 in (5,6) else None
            elif pattern == 'moving':
                selected = glfw.KEY_D if n%60 < 30 else glfw.KEY_A
            elif pattern == 'rotation':
                selected = glfw.KEY_Q if n%60 < 30 else glfw.KEY_E
            elif pattern == 'limit':
                selected = glfw.KEY_S
            if selected is not None:
                viewer._key_repeated_set={selected}
                event=state['event']
                if event['sampled_at'] is None:
                    event['sampled_at']=time.perf_counter()
                    event['p']=env.env.get_p_body('tcp_link').copy()
        viewer._poll_events=poll
        consume_times=[]
        def consumed(a,kw,value):
            consume_times.append(time.perf_counter())
            event=state['event']
            if event and event['sampled_at'] is not None and np.any(value[0][:6]) and 'consumed_at' not in event:
                event['consumed_at']=time.perf_counter()
        measure(env,'teleop_robot','teleop_ms',consumed)
        def commanded(a,kw,value):
            event=state['event']
            if event and event['sampled_at'] is not None and np.any(np.asarray(a[0])[:6]) and 'command_at' not in event:
                event['command_at']=time.perf_counter()
        measure(env,'step','control_ms',commanded)
        def physics_done(a,kw,value):
            event=state['event']
            if event and event['sampled_at'] is not None and 'physics_at' not in event and np.linalg.norm(env.env.get_p_body('tcp_link')-event['p'])>1e-5:
                event['physics_at']=time.perf_counter()
        measure(env,'step_env','physics_ms',physics_done)
        original_camera=env.env.get_fixed_cam_rgb
        def camera(cam_name):
            start=time.perf_counter()
            rgb=original_camera(cam_name)
            key='camera_'+cam_name+'_ms'
            current[key]=current.get(key,0)+(time.perf_counter()-start)*1000
            return rgb
        env.env.get_fixed_cam_rgb=camera
        original_render=env.render
        def render(*a,**kw):
            rendered_p=env.env.get_p_body('tcp_link').copy()
            start=time.perf_counter()
            original_render(*a,**kw)
            current['render_ms']=current.get('render_ms',0)+(time.perf_counter()-start)*1000
            event=state['event']
            if event and event['sampled_at'] is not None and 'visible_at' not in event and np.linalg.norm(rendered_p-event['p'])>1e-5:
                event['visible_at']=time.perf_counter()
            frame_metrics.append(current.copy())
            current.clear()
            state['renders']+=1
            if state['renders']>=args.frames:
                viewer.is_alive=False
        env.render=render
        state['consume_times']=consume_times
        return env
    def create_dataset(*a,**kw):
        dataset=original_create(*a,**kw)
        measure(dataset,'add_frame','enqueue_ms')
        return dataset
    original_resize=module.observation_image
    def resize(*a,**kw):
        start=time.perf_counter()
        value=original_resize(*a,**kw)
        current['resize_ms']=current.get('resize_ms',0)+(time.perf_counter()-start)*1000
        return value
    with tempfile.TemporaryDirectory(prefix='piper_latency_'+name+'_') as temp:
        with patch.object(module,'make_env',factory),patch.object(module.LeRobotDataset,'create',side_effect=create_dataset),patch.object(module,'observation_image',resize):
            module.collect(root=Path(temp)/'diagnostic',episodes=1,robot='piper_x',seed=0)
    finish_event()
    rows=frame_metrics[10:]
    keys=sorted(set().union(*(row.keys() for row in rows)))
    summary={key:{'mean_ms':float(np.mean([row.get(key,0) for row in rows])),
                  'p95_ms':float(np.percentile([row.get(key,0) for row in rows],95))}
             for key in keys}
    latencies={}
    for key in (events[0] if events else {}):
        values=[event[key] for event in events]
        latencies[key]={'mean_ms':float(np.mean(values)),'p95_ms':float(np.percentile(values,95)),
                        'min_ms':min(values),'max_ms':max(values)}
    core=('teleop_ms','control_ms','physics_ms','camera_agentview_ms','camera_egocentric_ms','camera_sideview_ms','render_ms','resize_ms','enqueue_ms')
    work=[sum(row.get(key,0) for key in core) for row in rows]
    periods=np.diff(state['consume_times'][10:])*1000
    return {'pattern':pattern,'gpu':state['gpu'],'sample_count':len(events),'latencies':latencies,'components':summary,
            'work_mean_ms':float(np.mean(work)),'work_p95_ms':float(np.percentile(work,95)),
            'control_interval_mean_ms':float(np.mean(periods)),'control_interval_p95_ms':float(np.percentile(periods,95)),
            'over_50ms_frames':sum(x>50 for x in work),'frame_count':len(rows),'samples':events}

if args.legacy_source:
    spec=importlib.util.spec_from_file_location('piper_legacy_collect_benchmark',args.legacy_source)
    legacy=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.REPO=current_module.REPO
    results['before']=run(legacy,'before')
    args.output.write_text(json.dumps(results,indent=2))
for pattern in args.patterns:
    label='after' if pattern=='sparse' else 'after_'+pattern
    results[label]=run(current_module,'after',pattern)
    args.output.write_text(json.dumps(results,indent=2))
print('COLLECT_LATENCY_RESULT',json.dumps(results),flush=True)

