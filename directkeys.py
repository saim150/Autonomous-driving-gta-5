# directkeys.py (optimized for F:\FYP\fypenv)
import ctypes
import time
import threading
from queue import Queue

# DirectInput scan codes (https://docs.microsoft.com/en-us/windows/win32/inputdev/virtual-key-codes)
W = 0x11  # 'W' - Forward
A = 0x1E  # 'A' - Left
S = 0x1F  # 'S' - Reverse
D = 0x20  # 'D' - Right
NP_2 = 0x50  # Numpad 2
NP_4 = 0x4B  # Numpad 4
NP_6 = 0x4D  # Numpad 6
NP_8 = 0x48  # Numpad 8

# C struct definitions
PUL = ctypes.POINTER(ctypes.c_ulong)

class KeyBdInput(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort),
                ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", PUL)]

class HardwareInput(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_ulong),
                ("wParamL", ctypes.c_short),
                ("wParamH", ctypes.c_ushort)]

class MouseInput(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", PUL)]

class Input_I(ctypes.Union):
    _fields_ = [("ki", KeyBdInput),
                ("mi", MouseInput),
                ("hi", HardwareInput)]

class Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong),
                ("ii", Input_I)]

# Constants
SendInput = ctypes.windll.user32.SendInput
INPUT_KEYBOARD = ctypes.c_ulong(1)
KEYEVENTF_SCANCODE = 0x0008
KEYEVENTF_KEYUP = 0x0002

# Keypress queue and thread
key_queue = Queue(maxsize=10)
lock = threading.Lock()

def press_key_worker():
    """Worker thread to handle keypresses asynchronously."""
    while True:
        key_code, press = key_queue.get()
        if key_code is None:  # Exit signal
            break
        extra = ctypes.c_ulong(0)
        ii_ = Input_I()
        flags = KEYEVENTF_SCANCODE if press else (KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)
        ii_.ki = KeyBdInput(0, key_code, flags, 0, ctypes.pointer(extra))
        x = Input(INPUT_KEYBOARD, ii_)
        with lock:
            SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))
        key_queue.task_done()

# Start keypress thread
key_thread = threading.Thread(target=press_key_worker, daemon=True)
key_thread.start()

def PressKey(hexKeyCode):
    """Simulate pressing a key."""
    key_queue.put((hexKeyCode, True))

def ReleaseKey(hexKeyCode):
    """Simulate releasing a key."""
    key_queue.put((hexKeyCode, False))

def cleanup():
    """Clean up thread on exit."""
    key_queue.put((None, None))
    key_thread.join()

# Test script
if __name__ == '__main__':
    print("Pressing W for 1 second...")
    PressKey(W)
    time.sleep(1)
    ReleaseKey(W)
    print("Released W")
    time.sleep(1)
    cleanup()