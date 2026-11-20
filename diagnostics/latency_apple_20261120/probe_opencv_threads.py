import sys,runpy,cv2
from mujoco_env.y_env_piper import PiperXEnv
threads=int(sys.argv[1]);output=sys.argv[2]
if threads>0: cv2.setNumThreads(threads)
PiperXEnv.TELEOP_TRANSLATION_STEP=.002
print('BENCH_SETTINGS',{'opencv_threads':cv2.getNumThreads(),'translation_step':PiperXEnv.TELEOP_TRANSLATION_STEP},flush=True)
sys.argv=['diagnostics/benchmark_collect_latency.py','--frames','180','--patterns','sparse','--output',output]
runpy.run_path(sys.argv[0],run_name='__main__')
