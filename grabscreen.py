# grabscreen.py (optimized for F:\FYP\fypenv)
import cv2
import numpy as np
import win32gui
import win32ui
import win32con
import win32api
import threading
from queue import Queue
import time  # Added to resolve 'time is not defined' error

# Precompute constants
DESKTOP_HWND = win32gui.GetDesktopWindow()
SRCCOPY = win32con.SRCCOPY
BGRA2RGB = cv2.COLOR_BGRA2RGB

# Shared resources for thread safety
screen_queue = Queue(maxsize=1)  # Single latest frame
lock = threading.Lock()
stop_event = threading.Event()  # For graceful thread termination

def screen_capture_worker(region=None):
    """Background thread for continuous screen capture."""
    # Preallocate DC and bitmap objects
    hwindc = win32gui.GetWindowDC(DESKTOP_HWND)
    srcdc = win32ui.CreateDCFromHandle(hwindc)
    memdc = srcdc.CreateCompatibleDC()

    try:
        while not stop_event.is_set():
            # Get region dimensions
            if region:
                left, top, x2, y2 = region
                width = x2 - left + 1
                height = y2 - top + 1
            else:
                width = win32api.GetSystemMetrics(win32con.SM_CXVIRTUALSCREEN)
                height = win32api.GetSystemMetrics(win32con.SM_CYVIRTUALSCREEN)
                left = win32api.GetSystemMetrics(win32con.SM_XVIRTUALSCREEN)
                top = win32api.GetSystemMetrics(win32con.SM_YVIRTUALSCREEN)

            # Create and configure bitmap
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(srcdc, width, height)
            memdc.SelectObject(bmp)

            # Capture screen
            with lock:
                memdc.BitBlt((0, 0), (width, height), srcdc, (left, top), SRCCOPY)

            # Convert to numpy array
            signedIntsArray = bmp.GetBitmapBits(True)
            img = np.frombuffer(signedIntsArray, dtype='uint8')
            img.shape = (height, width, 4)

            # Convert BGRA to RGB
            img_rgb = cv2.cvtColor(img, BGRA2RGB)

            # Put in queue (overwrites old frame if full)
            try:
                screen_queue.put_nowait(img_rgb)
            except:
                pass  # Ignore if queue is full

            # Clean up bitmap
            win32gui.DeleteObject(bmp.GetHandle())

            # Small delay to reduce CPU load
            time.sleep(0.001)  # Line 68: Now works with 'time' imported

    finally:
        # Cleanup resources
        srcdc.DeleteDC()
        memdc.DeleteDC()
        win32gui.ReleaseDC(DESKTOP_HWND, hwindc)

def grab_screen(region=None):
    """Retrieve the latest screen capture."""
    if screen_queue.empty():
        # Fallback to immediate capture if queue is empty
        hwindc = win32gui.GetWindowDC(DESKTOP_HWND)
        srcdc = win32ui.CreateDCFromHandle(hwindc)
        memdc = srcdc.CreateCompatibleDC()
        
        if region:
            left, top, x2, y2 = region
            width = x2 - left + 1
            height = y2 - top + 1
        else:
            width = win32api.GetSystemMetrics(win32con.SM_CXVIRTUALSCREEN)
            height = win32api.GetSystemMetrics(win32con.SM_CYVIRTUALSCREEN)
            left = win32api.GetSystemMetrics(win32con.SM_XVIRTUALSCREEN)
            top = win32api.GetSystemMetrics(win32con.SM_YVIRTUALSCREEN)

        bmp = win32ui.CreateBitmap()
        bmp.CreateCompatibleBitmap(srcdc, width, height)
        memdc.SelectObject(bmp)
        memdc.BitBlt((0, 0), (width, height), srcdc, (left, top), SRCCOPY)

        signedIntsArray = bmp.GetBitmapBits(True)
        img = np.frombuffer(signedIntsArray, dtype='uint8')
        img.shape = (height, width, 4)

        srcdc.DeleteDC()
        memdc.DeleteDC()
        win32gui.ReleaseDC(DESKTOP_HWND, hwindc)
        win32gui.DeleteObject(bmp.GetHandle())

        return cv2.cvtColor(img, BGRA2RGB)

    return screen_queue.get_nowait()  # Fetch latest frame

def cleanup():
    """Stop the capture thread gracefully."""
    stop_event.set()
    capture_thread.join()

# Start capture thread with GTA 5 region
capture_thread = threading.Thread(target=screen_capture_worker, args=((0, 40, 1914, 1085),), daemon=True)
capture_thread.start()

# Test script
if __name__ == '__main__':
    print("Capturing screen at 1920x1080 (Ctrl+C or 'q' to exit)...")
    try:
        while True:
            screen = grab_screen(region=(0, 40, 1914, 1085))
            cv2.imshow('Screen Capture', cv2.resize(screen, (957, 522)))  # Half size for display
            from getkeys import key_check
            if 'Q' in key_check():
                cv2.destroyAllWindows()
                cleanup()
                break
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cv2.destroyAllWindows()
                cleanup()
                break
    except KeyboardInterrupt:
        cleanup()
        cv2.destroyAllWindows()
        print("Stopped.")