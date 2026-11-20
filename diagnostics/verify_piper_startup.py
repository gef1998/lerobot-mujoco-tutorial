import os, json, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tutorial_v3 as tutorial
from mujoco_env.y_env_piper import PiperXEnv

assert PiperXEnv.OBJECT_BODY == 'body_obj_apple'
assert np.allclose(PiperXEnv.HOME_P,[.3,0,.97])
# A real Qt window and EGL camera rendering on this process's private X server.
env=tutorial.make_env(robot='piper_x',seed=42)
try:
    env.grab_image();env.render(teleop=True)
    print('GUI_NORMAL_OK',os.environ.get('QT_QPA_FONTDIR'),env.env.viewer.gpu_renderer,flush=True)
    assert Path(os.environ['QT_QPA_FONTDIR']).is_dir()
    assert 'body_obj_apple' in env.env.get_body_names(prefix='body_obj_')
finally: env.env.close_viewer()

# A reset error after GUI creation must explicitly release EGL resources.
viewers=[]
original_init=PiperXEnv.init_viewer
def remember(self):
    original_init(self)
    viewers.append(self.env.viewer)
try:
    with patch.object(PiperXEnv,'init_viewer',remember), patch.object(PiperXEnv,'reset',side_effect=RuntimeError('injected reset failure')):
        tutorial.make_env(robot='piper_x')
except RuntimeError as exc:
    assert str(exc)=='injected reset failure'
else: raise AssertionError('Expected injected failure')
assert viewers[-1]._closed and not viewers[-1].is_alive
assert not viewers[-1]._cam_renderers
print('CONSTRUCTOR_CLEANUP_OK',flush=True)
with patch.object(PiperXEnv,'OBJECT_BODY','body_obj_missing'),patch.object(PiperXEnv,'init_viewer',side_effect=AssertionError('Must fail before GUI')):
    try: tutorial.make_env(robot='piper_x')
    except ValueError as exc: assert 'task/scene mismatch' in str(exc)
    else: raise AssertionError('Expected scene mismatch')
print('SCENE_PREFLIGHT_OK',flush=True)

# Exercise the real collector/window/save/finalize path with synthetic actions.
make_env=tutorial.make_env
def factory(*args,**kwargs):
    env=make_env(*args,**kwargs)
    counter=0
    def teleop():
        nonlocal counter
        counter+=1
        assert counter<100,'Collector did not save'
        if counter==3:
            plate=np.array([.35,.1,.807])
            env.set_obj_pose(plate+[0,0,.05],plate)
        return np.array([.0001 if counter==1 else 0,0,0,0,0,0,0]),False
    env.teleop_robot=teleop
    return env
with tempfile.TemporaryDirectory(prefix='piper_startup_gui_test_') as folder:
    root=Path(folder)/'dataset'
    with patch.object(tutorial,'make_env',factory):
        tutorial.collect(root=root,robot='piper_x',episodes=1,seed=42)
    info=json.loads((root/'meta/info.json').read_text())
    assert info['total_episodes']==1
    assert tutorial.dataset_robot(root)=='piper_x'
    dataset=tutorial.open_dataset(tutorial.repo_id_for('piper_x'),root=root)
    assert dataset[0]['task']=='Put the apple on the plate'
    print('GUI_COLLECT_SAVE_OK',info['total_episodes'],info['total_frames'],flush=True)
print('ALL_STARTUP_GUI_CHECKS_PASSED',flush=True)
