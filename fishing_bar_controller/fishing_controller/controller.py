"""Fishing bar controller.  F8 = on/off, F9 = quit.
pip install opencv-python numpy mss keyboard pyautogui
"""
import time

import cv2
import keyboard
import mss
import numpy as np
import random
import pyautogui

FPS = 120
DEAD_ZONE = 0.04   # fraction of bar width treated as "centered"
LEAD = 0.05        # seconds of look-ahead to limit overshoot (0 = off)

# Full loop: popup gone -> wait -> Esc -> click at the mouse position -> detect again
CAST_DELAY = 2.0   # seconds after the popup closes
CLICK_DELAY = 1  # pause between Esc and the click
CAST_RETRY = 10.0   # click again if no popup this long after a click


def find_bar(hsv):
    """Return (x, y, w, h) of the red-yellow-green-yellow-red bar, or None."""
    mask = cv2.inRange(hsv, (0, 120, 120), (90, 255, 255))
    mask |= cv2.inRange(hsv, (170, 120, 120), (179, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(c)
        if w < 120 or not 5 < w / h < 16:
            continue
        hue = hsv[y + h // 2, x:x + w, 0].astype(int)
        n = w // 10
        left, mid, right = (np.median(hue[:n]),
                            np.median(hue[w // 2 - n:w // 2 + n]),
                            np.median(hue[-n:]))
        red = lambda v: v < 15 or v > 170
        if red(left) and red(right) and 35 <= mid <= 90:
            return x, y, w, h
    return None


def find_pointer(hsv, bar):
    """Return x of the two blue triangles (top and bottom), or None."""
    x, y, w, h = bar
    y0, y1 = max(0, y - h // 3), y + h + h // 3
    blue = cv2.inRange(hsv[y0:y1, x:x + w], (90, 120, 80), (135, 255, 255))
    half = blue.shape[0] // 2
    xs = []
    for part in (blue[:half], blue[half:]):
        cols = np.count_nonzero(part, axis=0)
        if cols.max(initial=0) < 2:
            return None
        xs.append(np.mean(np.flatnonzero(cols == cols.max())))
    if abs(xs[0] - xs[1]) > 0.04 * w:   # the two triangles must line up
        return None
    return x + sum(xs) / 2


def hold(key, held):
    """Hold `key` (or nothing), releasing whatever was held before."""
    if key != held:
        if held:
            keyboard.release(held)
        if key:
            keyboard.press(key)
    return key


def cast(press_esc):
    """Optionally press Esc, then click wherever the mouse is pointing."""
    if press_esc:
        keyboard.press("esc")
        time.sleep(0.05)
        keyboard.release("esc")
        time.sleep(CLICK_DELAY)
    pyautogui.mouseDown()
    time.sleep(0.05)          # games can miss an instant click
    pyautogui.mouseUp()
    print("ESC + CLICK" if press_esc else "CLICK AGAIN")


def main():
    global CAST_RETRY
    enabled = f8_prev = False
    held = region = None
    last_x = last_t = 0.0
    velocity = 0.0
    next_cast = float("inf")
    need_esc = False

    with mss.mss() as sct:
        screen = sct.monitors[1]
        print("OFF. F8 = on/off, F9 = quit")
        try:
            while not keyboard.is_pressed("f9"):
                start = time.perf_counter()

                f8 = keyboard.is_pressed("f8")
                if f8 and not f8_prev:
                    enabled = not enabled
                    print("ON" if enabled else "OFF")
                    next_cast = float("inf")   # first cast is yours
                f8_prev = f8

                area = region or screen
                frame = np.asarray(sct.grab(area))[:, :, :3]  # already BGR
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                bar = find_bar(hsv)
                key = None

                if bar is None:
                    if region is not None:
                        print("POPUP CLOSED, waiting for the next one")
                        next_cast = start + CAST_DELAY
                        need_esc = True      # close the result window once
                    region, last_t = None, 0.0        # popup gone: search full screen
                else:
                    next_cast = float("inf")
                    x, y, w, h = bar
                    if region is None:                # lock onto the popup area only
                        left = max(screen["left"], area["left"] + x - 30)
                        top = max(screen["top"], area["top"] + y - 20)
                        region = {"left": left, "top": top,
                                  "width": w + 60, "height": h + 40}
                        print("POPUP DETECTED")

                    px = find_pointer(hsv, bar)
                    if px is not None:
                        now = time.perf_counter()
                        err = (px - (x + w / 2)) / w   # -0.5 left edge, +0.5 right edge
                        if last_t:
                            v = (err - last_x) / (now - last_t)
                            velocity = 0.6 * velocity + 0.4 * v
                        else:
                            velocity = 0.0
                        last_x, last_t = err, now
                        predicted = err + velocity * LEAD
                        if predicted < -DEAD_ZONE:
                            key = "right"
                        elif predicted > DEAD_ZONE:
                            key = "left"

                held = hold(key if enabled else None, held)
                if enabled and start >= next_cast:
                    cast(need_esc)
                    need_esc = False
                    next_cast = time.perf_counter() + CAST_RETRY
                    CAST_RETRY = random.uniform(8.0, 12.0)  # randomize retry time to avoid detection

                time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - start)))
        finally:
            hold(None, held)


if __name__ == "__main__":
    main()