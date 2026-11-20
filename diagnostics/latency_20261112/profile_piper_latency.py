"""Temporary read-only timing harness. UI uses a private Xvfb display."""
import os, time, json, tempfile, argparse, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2
import glfw
import tutorial_v3 as t
import mujoco_env.y_env as base
import mujoco_env.ik as ikmod

parser=argparse.ArgumentParser()
parser.add_argument('--output',required=True)
parser.add_argument('--frames',type=int,default=90)
a=parser.parse_args()
env=t.make_env(robot='piper_x',seed=0)
viewer=env.env.viewer
report={'created_at':__import__('datetime').datetime.now().isoformat(),
        'display_backend':'EGL GPU + OpenCV on private Xvfb',
        'period_ms':50,'frames_per_scenario':a.frames,'scenarios':{},'step_response':{}}
try:
    from OpenGL.GL import glGetString,GL_RENDERER,GL_VENDOR
    viewer._main._gl_context.make_current()
    report['gl_renderer']=glGetString(GL_RENDERER).decode()
    report['gl_vendor']=glGetString(GL_VENDOR).decode()
except Exception as e: report['gl_query_error']=str(e)

current={}
frames=[]
scenario_name=''
frame_index=0
event=None
virtual_key=None
real_poll=viewer._poll_events
def poll():
    global event
    real_poll()
    viewer._key_pressed_set=set()
    viewer._key_repeated_set=set()
    if virtual_key is not None:
        viewer._key_repeated_set={virtual_key}
        if event is not None and event.get('sampled_at') is None:
            event['sampled_at']=time.perf_counter()
            event['p_at_sample']=env.env.get_p_body('tcp_link').copy()
viewer._poll_events=poll
wrappers=[]
def wrap(obj,name,key,callback=None):
    original=getattr(obj,name)
    def measured(*args,**kwargs):
        start=time.perf_counter()
        result=original(*args,**kwargs)
        current[key]=current.get(key,0)+(time.perf_counter()-start)*1000
        if callback:callback(result)
        return result
    setattr(obj,name,measured)
    wrappers.append((obj,name,original))
wrap(viewer._main,'update_scene','main_scene_ms')
wrap(viewer._main,'render','main_gpu_readback_ms')
wrap(viewer,'_compose','overlay_compose_ms')
wrap(cv2,'imshow','imshow_ms')
wrap(cv2,'waitKey','qt_wait_ms')
wrap(viewer,'_poll_events','key_poll_ms')
real_ik=base.solve_ik
def solve(*args,**kwargs):
    start=time.perf_counter()
    result=real_ik(*args,**kwargs)
    current['ik_solver_ms']=current.get('ik_solver_ms',0)+(time.perf_counter()-start)*1000
    current['ik_calls']=current.get('ik_calls',0)+1
    return result
base.solve_ik=solve
real_dq=ikmod.get_dq_from_ik_info
def dq(*args,**kwargs):
    current['ik_iterations']=current.get('ik_iterations',0)+1
    return real_dq(*args,**kwargs)
ikmod.get_dq_from_ik_info=dq

def timed(key,func):
    start=time.perf_counter()
    result=func()
    current[key]=current.get(key,0)+(time.perf_counter()-start)*1000
    return result
def summary(rows):
    keys=sorted(set().union(*(r.keys() for r in rows)))
    return {k:{'mean':float(np.mean([r.get(k,0) for r in rows])),
               'p50':float(np.median([r.get(k,0) for r in rows])),
               'p95':float(np.percentile([r.get(k,0) for r in rows],95)),
               'max':float(max(r.get(k,0) for r in rows))}
            for k in keys}
def key_for(name,n):
    if name=='idle':return None
    if name=='limit':return glfw.KEY_S
    if name=='rotation':return glfw.KEY_Q if n<a.frames//2 else glfw.KEY_E
    if n<10:return None
    if n<35:return glfw.KEY_D
    if n<60:return glfw.KEY_A
    return None

temporary=tempfile.TemporaryDirectory(prefix='piper_latency_')
try:
    for scenario_name in ('idle','moving','recording','rotation','limit'):
        env.reset(0)
        frames=[]
        event={'sampled_at':None} if scenario_name=='moving' else None
        dataset=None
        if scenario_name=='recording':
            dataset=t.LeRobotDataset.create(repo_id='local/piper_latency_diagnostic',
                  root=Path(temporary.name)/'dataset',robot_type='piper_x',
                  fps=20,features=t.features(),use_videos=False,video_backend='pyav',
                  image_writer_threads=4,image_writer_processes=0)
        next_tick=time.perf_counter()
        cycle_starts=[]
        for frame_index in range(a.frames):
            current={}
            start=time.perf_counter()
            cycle_starts.append(start)
            virtual_key=key_for(scenario_name,frame_index)
            def physics():
                for _ in range(25):
                    env.step_env()
                    env.env.is_viewer_alive()
            timed('physics_25_steps_ms',physics)
            if event is not None and event.get('sampled_at') is not None and 'physics_response_at' not in event:
                if np.linalg.norm(env.env.get_p_body('tcp_link')-event['p_at_sample'])>1e-5:
                    event['physics_response_at']=time.perf_counter()
            action,reset=timed('teleop_math_ms',env.teleop_robot)
            if event is not None and event.get('sampled_at') is not None and 'action_consumed_at' not in event and np.any(action[:6]):
                event['action_consumed_at']=time.perf_counter()
            agent=timed('camera_agent_ms',lambda:env.env.get_fixed_cam_rgb('agentview'))
            wrist=timed('camera_wrist_ms',lambda:env.env.get_fixed_cam_rgb('egocentric'))
            side=timed('camera_side_ms',lambda:env.env.get_fixed_cam_rgb('sideview'))
            env.rgb_agent,env.rgb_ego,env.rgb_side=agent,wrist,side
            state=timed('state_ms',env.get_ee_pose)
            timed('control_total_ms',lambda:env.step(action))
            if event is not None and 'action_consumed_at' in event and 'command_ready_at' not in event:
                event['command_ready_at']=time.perf_counter()
            if dataset is not None:
                def save_frame():
                    cmd=np.r_[env.q[:6],env.commanded_gripper()].astype(np.float32)
                    dataset.add_frame({'observation.images.agent':t.observation_image(agent),
                         'observation.images.wrist':t.observation_image(wrist),
                         'observation.state':state,'action':cmd,
                         'obj_init':env.obj_init_pose.astype(np.float32),'task':t.TASK})
                timed('record_resize_enqueue_ms',save_frame)
            visible_motion=event is not None and event.get('sampled_at') is not None and np.linalg.norm(env.env.get_p_body('tcp_link')-event['p_at_sample'])>1e-5
            timed('render_total_ms',lambda:env.render(teleop=True))
            if visible_motion and 'visible_frame_ready_at' not in event:
                event['visible_frame_ready_at']=time.perf_counter()
            current['work_total_ms']=(time.perf_counter()-start)*1000
            current['deadline_overrun_ms']=max(0,current['work_total_ms']-50)
            frames.append(current.copy())
            next_tick+=.05
            delay=next_tick-time.perf_counter()
            if delay>0:time.sleep(delay)
            else:next_tick=time.perf_counter()
        if dataset is not None:
            dataset.save_episode()
            dataset.finalize()
        rows=frames[10:]
        stats=summary(rows)
        stats['actual_control_interval_ms']={'mean':float(np.mean(np.diff(cycle_starts[10:]))*1000),
                                            'p95':float(np.percentile(np.diff(cycle_starts[10:]),95)*1000)}
        stats['over_budget_frames']=sum(r['work_total_ms']>50 for r in rows)
        stats['sample_count']=len(rows)
        if event is not None and event.get('sampled_at') is not None:
            sampled=event['sampled_at']
            stats['sample_to_event_ms']={k:1000*(v-sampled) for k,v in event.items()
                                         if k.endswith('_at') and k!='sampled_at'}
        report['scenarios'][scenario_name]=stats
        Path(a.output).write_text(json.dumps(report,indent=2))
        print('SCENARIO',scenario_name,json.dumps(stats),flush=True)
    virtual_key=None
    for axis in range(3):
        env.reset(0)
        initial=env.env.get_p_body('tcp_link').copy()
        delta=np.zeros(3);delta[axis]=.02
        env.step(np.r_[delta,np.zeros(4)])
        samples=[]
        for step in range(500):
            env.step_env()
            samples.append(float(env.env.get_p_body('tcp_link')[axis]-initial[axis]))
        final=samples[-1]
        def crossing(fraction):
            return next(((i+1)*2 for i,x in enumerate(samples) if x>=fraction*final),None)
        report['step_response'][['x','y','z'][axis]]={'requested_step_mm':20,'final_step_mm':final*1000,
            't10_sim_ms':crossing(.1),'t50_sim_ms':crossing(.5),'t90_sim_ms':crossing(.9),
            't98_sim_ms':crossing(.98),'maximum_step_mm':max(samples)*1000}
    Path(a.output).write_text(json.dumps(report,indent=2))
    print('PROFILE_COMPLETE',a.output,flush=True)
finally:
    base.solve_ik=real_ik
    ikmod.get_dq_from_ik_info=real_dq
    for obj,name,original in reversed(wrappers):setattr(obj,name,original)
    env.env.close_viewer()
    temporary.cleanup()

