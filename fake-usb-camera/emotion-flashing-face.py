#!/usr/bin/env python3
from pathlib import Path
import time
import timeit

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 1280, 720


def load_frames(image_path=None):
    if image_path is None:
        image_path = Path(__file__).resolve().with_name("singer-iu.jpg")
    # pyfakewebcam expects RGB uint8 frames matching the device dimensions.
    with Image.open(image_path) as image:
        face = np.array(image.convert("RGB").resize((WIDTH, HEIGHT)))
    black = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    return face, black


def main():
    import pyfakewebcam

    frames = load_frames()
    cam = pyfakewebcam.FakeWebcam('/dev/video20', WIDTH, HEIGHT)
    cam.print_capabilities()

    while True:
        for frame in frames:
            t1 = timeit.default_timer()
            cam.schedule_frame(frame)
            t2 = timeit.default_timer()
            print('write time:{}'.format(t2-t1))
            time.sleep(1/60)


if __name__ == "__main__":
    main()
