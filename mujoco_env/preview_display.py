"""Qt preview process reading the latest BGR image from a shared mmap."""
import argparse
import fcntl
import mmap
import os
import struct
import time

import cv2
import numpy as np

HEADER = struct.Struct('!QQ')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--title', required=True)
    parser.add_argument('--buffer', required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if not os.path.isdir(os.environ.get('QT_QPA_FONTDIR', '')):
        if os.path.isdir('/usr/share/fonts/truetype/dejavu'):
            os.environ['QT_QPA_FONTDIR'] = '/usr/share/fonts/truetype/dejavu'
    fd = os.open(args.buffer, os.O_RDWR)
    shared = mmap.mmap(fd, HEADER.size + args.width*args.height*3)
    pixels = np.ndarray((args.height, args.width, 3), dtype=np.uint8,
                        buffer=shared, offset=HEADER.size)
    cv2.namedWindow(args.title, cv2.WINDOW_AUTOSIZE)
    cv2.waitKey(1)
    print('READY', flush=True)
    previous = 0
    try:
        while True:
            if previous:
                try:
                    if cv2.getWindowProperty(args.title, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
            frame = None
            # Hold the lock only for the copy, never for Qt or desktop updates.
            fcntl.flock(fd, fcntl.LOCK_SH)
            try:
                sequence, frame_id = HEADER.unpack_from(shared)
                if sequence != previous:
                    frame = pixels.copy()
                    previous = sequence
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
            stage0 = time.perf_counter()
            if frame is not None:
                cv2.imshow(args.title, frame)
            stage1 = time.perf_counter()
            key = cv2.waitKey(1) & 0xff
            stage2 = time.perf_counter()
            if frame is not None:
                print(f'PRESENTED {frame_id} {stage2:.9f} {(stage1-stage0)*1000:.4f} {(stage2-stage1)*1000:.4f}', flush=True)
            if key == 27:
                break
    finally:
        try:
            cv2.destroyWindow(args.title)
            cv2.waitKey(1)
        except cv2.error:
            pass
        del pixels
        shared.close()
        os.close(fd)


if __name__ == '__main__':
    main()
