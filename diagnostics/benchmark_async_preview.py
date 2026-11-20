"""Compare synchronous/asynchronous collect on private Xvfb; no task demonstrations."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import time
from unittest.mock import patch

import glfw
import numpy as np
import tutorial_v3 as current

parser=argparse.ArgumentParser()
parser.add_argument('--baseline',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--frames',type=int,default=240)
parser.add_argument('--modes',nargs='+',choices=['before','after'],default=['before','after'])
args=parser.parse_args()
spec=importlib.util.spec_from_file_location('sync_preview_baseline',args.baseline)
baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline);baseline.REPO=current.REPO

def run(module):
    state={'poll':0,'render':0,'event':None,'cycle_start':None}
    lock=threading.Lock();events=[];cycles=[];render_costs=[]
    original_factory=current.make_env
    def finish():
        event=state['event']
        if event is not None and event.get('ready') is not None:
            events.append((event['ready']-event['sampled'])*1000)
    def ready(packet,at):
        with lock:
            event=state['event']
            if event is not None and event.get('ready') is None and np.linalg.norm(packet['tcp']-event['p'])>1e-5:
                event['ready']=at
    def factory(*a,**kw):
        env=original_factory(*a,**kw);viewer=env.env.viewer
        viewer._preview_presented_callback=ready
        poll=viewer._poll_events
        def poll_input():
            poll();n=state['poll'];state['poll']+=1
            with lock:
                if n%30==0:
                    finish();state['event']=None
                selected=n%30 in (5,6)
                if selected and state['event'] is None:
                    state['event']={'sampled':time.perf_counter(),'p':env.env.get_p_body('tcp_link').copy(),'ready':None}
            viewer._key_pressed_set=set()
            viewer._key_repeated_set={glfw.KEY_D} if selected else set()
        viewer._poll_events=poll_input
        teleop=env.teleop_robot
        def action():
            state['cycle_start']=time.perf_counter()
            return teleop()
        env.teleop_robot=action
        render=env.render
        def draw(*a,**kw):
            begin=time.perf_counter();render(*a,**kw);end=time.perf_counter()
            if viewer._async_preview is None:
                ready({'tcp':env.env.get_p_body('tcp_link').copy()},end)
            cycles.append((end-state['cycle_start'])*1000)
            render_costs.append((end-begin)*1000)
            state['render']+=1
            if state['render']>=args.frames:viewer.is_alive=False
        env.render=draw
        state['env']=env
        return env
    with tempfile.TemporaryDirectory(prefix='async_preview_benchmark_') as folder:
        with patch.object(module,'make_env',factory):
            started=time.perf_counter()
            module.collect(root=Path(folder)/'dataset',robot='piper_x',episodes=1,seed=0,translation_step=.002)
            elapsed=time.perf_counter()-started
    with lock:finish()
    rows=cycles[10:];renders=render_costs[10:]
    viewer=state['env'].env.viewer;pipe=viewer._async_preview
    return {'control_work_mean_ms':float(np.mean(rows)),'control_work_p95_ms':float(np.percentile(rows,95)),
            'preview_submission_mean_ms':float(np.mean(renders)),'over_50ms_cycles':sum(t>50 for t in rows),
            'cycle_count':len(rows),'sampled_to_preview_mean_ms':float(np.mean(events)),
            'sampled_to_preview_p95_ms':float(np.percentile(events,95)),'response_samples':events,
            'preview_submitted':None if pipe is None else pipe.submitted,
            'preview_rendered':None if pipe is None else pipe.rendered,
            'preview_presented':None if pipe is None else pipe.presented,
            'render_stage_means_ms':None if pipe is None else np.mean(pipe.stage_samples,axis=0).tolist(),
            'display_stage_means_ms':None if pipe is None else np.mean(pipe.display_samples,axis=0).tolist(),'elapsed_with_startup_s':elapsed}

results={}
for label,module in [('before',baseline),('after',current)]:
    if label not in args.modes:continue
    results[label]=run(module)
    args.output.write_text(json.dumps(results,indent=2)+'\n')
    print('ASYNC_BENCHMARK',label,json.dumps(results[label]),flush=True)
