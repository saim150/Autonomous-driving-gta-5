# getkeys.py (optimized for F:\FYP\fypenv)
import win32api as wapi
import time
import threading
from queue import Queue

# Relevant keys for GTA 5 control and pausing
KEYS_TO_CHECK = {
    'W': ord('W'),  # Forward
    'A': ord('A'),  # Left
    'S': ord('S'),  # Reverse
    'D': ord('D'),  # Right
    'T': ord('T'),  # Pause toggle
    'Q': ord('Q'),  # Quit (added for consistency with play.py)
}

# Shared key state queue
key_queue = Queue(maxsize=1)  # Single latest state
stop_event = threading.Event()

def key_polling_worker():
    """Background thread to poll keys efficiently."""
    while not stop_event.is_set():
        keys = []
        for key, code in KEYS_TO_CHECK.items():
            if wapi.GetAsyncKeyState(code) & 0x8000:  # Check high bit for key down
                keys.append(key)
        try:
            key_queue.put_nowait(keys)  # Non-blocking, overwrites if full
        except:
            pass  # Ignore if queue is full
        time.sleep(0.001)  # High-frequency polling, minimal CPU load

# Start polling thread
polling_thread = threading.Thread(target=key_polling_worker, daemon=True)
polling_thread.start()

def key_check():
    """Retrieve the latest key state."""
    try:
        return key_queue.get_nowait()  # Non-blocking fetch
    except:
        return []  # Return empty if no state yet

def cleanup():
    """Stop the polling thread gracefully."""
    stop_event.set()
    polling_thread.join()

# Test script
if __name__ == '__main__':
    print("Press W, A, S, D, T, or Q to test (Ctrl+C to exit)...")
    try:
        while True:
            keys = key_check()
            if keys:
                print(f"Keys pressed: {keys}")
            time.sleep(0.1)  # Reduce console spam
    except KeyboardInterrupt:
        cleanup()
        print("Stopped.")