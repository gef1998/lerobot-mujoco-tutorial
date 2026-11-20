"""Bounded preview worker with private MuJoCo data/EGL and a shared-memory Qt UI.

Only preview requests may be replaced. Recording images use an independent,
ordered future in collect(), so slow display never silently drops dataset frames.
"""
import copy
import fcntl
import mmap
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import mujoco
import numpy as np

HEADER = struct.Struct('!QQ')


def put_latest(target, value):
    try:
        target.put_nowait(value)
    except queue.Full:
        try:
            target.get_nowait()
        except queue.Empty:
            pass
        target.put_nowait(value)


class AsyncPreview:
    def __init__(self, owner):
        self.owner = owner
        self.requests = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.last_frame_id = -1
        self.last_ready_at = None
        self.last_packet = None
        self.last_presented_at = None
        self.submitted = self.rendered = self.presented = 0
        self._closed = False
        self._process = self._reader = self.thread = None
        self._metadata = {}
        self.stage_samples = []
        self.display_samples = []
        self._metadata_lock = threading.Lock()
        self._directory = None
        self._fd = self._map = self._pixels = None
        self._sequence = 0
        self._pending = None
        self._old_cv_threads = cv2.getNumThreads()
        try:
            cv2.setNumThreads(1)
            # mmap on tmpfs: no per-frame pipe serialization or disk writes.
            directory = '/dev/shm' if os.path.isdir('/dev/shm') else None
            self._directory = tempfile.TemporaryDirectory(prefix='piper_preview_', dir=directory)
            buffer_path = str(Path(self._directory.name)/'frame.bin')
            self._fd = os.open(buffer_path, os.O_CREAT | os.O_RDWR, 0o600)
            size = HEADER.size + owner._width*owner._height*3
            os.ftruncate(self._fd, size)
            self._map = mmap.mmap(self._fd, size)
            self._pixels = np.ndarray((owner._height, owner._width, 3), dtype=np.uint8,
                                      buffer=self._map, offset=HEADER.size)
            self.model = copy.copy(owner.model)
            self.thread = threading.Thread(target=self._run, name='mujoco-preview-render', daemon=True)
            self.thread.start()
            if not self.ready.wait(20):
                raise RuntimeError('Preview renderer startup timed out')
            self.check_error()
            self._process = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name('preview_display.py')),
                 '--title', owner._title, '--buffer', buffer_path,
                 '--width', str(owner._width), '--height', str(owner._height)],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0,
                env=os.environ.copy())
            window_ready = threading.Event()
            def read_status():
                try:
                    for line in self._process.stdout:
                        fields = line.decode().split()
                        if fields == ['READY']:
                            window_ready.set()
                        elif len(fields) >= 3 and fields[0] == 'PRESENTED':
                            frame_id, at = int(fields[1]), float(fields[2])
                            if len(fields) == 5:
                                self.display_samples.append([float(fields[3]), float(fields[4])])
                                self.display_samples[:] = self.display_samples[-300:]
                            self.presented += 1
                            self.last_presented_at = at
                            with self._metadata_lock:
                                packet = self._metadata.get(frame_id)
                            callback = getattr(self.owner, '_preview_presented_callback', None)
                            if packet is not None and callback is not None:
                                callback(packet, at)
                except BaseException as error:
                    if not self.stop.is_set():
                        self.error = error
            self._reader = threading.Thread(target=read_status, name='preview-display-status', daemon=True)
            self._reader.start()
            if not window_ready.wait(15):
                raise RuntimeError('Preview window failed to start')
        except BaseException:
            self.close()
            raise

    @property
    def is_alive(self):
        self.check_error()
        return not self.stop.is_set() and self._process is not None and self._process.poll() is None

    def check_error(self):
        if self.error is not None:
            raise RuntimeError('Asynchronous preview failed') from self.error

    def begin_frame(self):
        self.check_error()
        if self._pending is not None:
            raise RuntimeError('Previous preview capture has not been completed')
        owner = self.owner
        state = np.empty(mujoco.mj_stateSize(owner.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(owner.model, owner.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        packet = {
            'id': self.submitted, 'state': state,
            'camera': copy.copy(owner.cam), 'option': copy.copy(owner.vopt),
            'markers': copy.deepcopy(owner._markers),
            'images_ready': threading.Event(),
            'tcp': owner.data.body('tcp_link').xpos.copy(),
            'sim_time': float(owner.data.time),
        }
        self.submitted += 1
        self._pending = packet
        put_latest(self.requests, packet)
        return packet['id']

    def submit(self, titles=None):
        self.check_error()
        if self._pending is None:
            self.begin_frame()
        packet = self._pending
        owner = self.owner
        packet['images'] = {k: np.array(v, copy=True) for k, v in owner._rgb_overlays.items()}
        packet['overlays'] = list(owner._overlays)
        packet['titles'] = dict(titles or {})
        self._pending = None
        packet['images_ready'].set()
        return packet['id']

    def _run(self):
        renderer = None
        try:
            from .egl_viewer import EGLViewer
            from .utils import add_title_to_img
            data = mujoco.MjData(self.model)
            renderer = EGLViewer(self.model, data, width=self.owner._width,
                                 height=self.owner._height, title=self.owner._title,
                                 maxgeom=self.owner._maxgeom, headless=True,
                                 prewarm_cameras=False)
            self.ready.set()
            while not self.stop.is_set():
                try:
                    packet = self.requests.get(timeout=.05)
                except queue.Empty:
                    continue
                stage0 = time.perf_counter()
                mujoco.mj_setState(self.model, data, packet['state'], mujoco.mjtState.mjSTATE_INTEGRATION)
                mujoco.mj_forward(self.model, data)
                packet['rendered_tcp'] = data.body('tcp_link').xpos.copy()
                renderer.cam = packet['camera']
                renderer.vopt = packet['option']
                renderer._markers = packet['markers']
                stage1 = time.perf_counter()
                # Render the main scene while the control thread captures the two
                # dataset cameras from the same, unchanged physical state.
                rgb = renderer.render_scene_rgb()
                stage2 = time.perf_counter()
                while not packet['images_ready'].wait(.05):
                    if self.stop.is_set():
                        return
                stage3 = time.perf_counter()
                renderer._overlays = packet['overlays']
                renderer._rgb_overlays = dict(packet['images'])
                for loc, title in packet['titles'].items():
                    if loc in renderer._rgb_overlays:
                        renderer._rgb_overlays[loc] = add_title_to_img(
                            renderer._rgb_overlays[loc], text=title, shape=(640, 480))
                renderer._compose(rgb)
                image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                stage4 = time.perf_counter()
                self.stage_samples.append([(stage1-stage0)*1000,(stage2-stage1)*1000,
                                           (stage3-stage2)*1000,(stage4-stage3)*1000])
                self.stage_samples[:] = self.stage_samples[-300:]
                self.last_frame_id = packet['id']
                self.last_ready_at = time.perf_counter()
                self.last_packet = packet
                self.rendered += 1
                callback = getattr(self.owner, '_preview_ready_callback', None)
                if callback is not None:
                    callback(packet, self.last_ready_at)
                with self._metadata_lock:
                    self._metadata[packet['id']] = {'id': packet['id'], 'tcp': packet['tcp'],
                                                    'sim_time': packet['sim_time']}
                    for key in list(self._metadata):
                        if key < packet['id'] - 16:
                            del self._metadata[key]
                fcntl.flock(self._fd, fcntl.LOCK_EX)
                try:
                    np.copyto(self._pixels, image)
                    self._sequence += 1
                    HEADER.pack_into(self._map, 0, self._sequence, packet['id'])
                finally:
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
        except BaseException as error:
            self.error = error
            self.stop.set()
        finally:
            self.ready.set()
            if renderer is not None:
                renderer.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop.set()
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=3)
        if self._reader is not None:
            self._reader.join(timeout=3)
        if self._process is not None:
            self._process.stdout.close()
        if self.thread is not None:
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise RuntimeError('Preview renderer did not stop')
        self._pixels = None
        if self._map is not None:
            self._map.close()
        if self._fd is not None:
            os.close(self._fd)
        if self._directory is not None:
            self._directory.cleanup()
        cv2.setNumThreads(self._old_cv_threads)
