import os
import time
import cv2
import numpy as np
import threading
import signal
import sys
import logging
import psutil
from queue import Queue, Empty, Full
from grabscreen import grab_screen, cleanup as gs_cleanup
from getkeys import key_check, cleanup as gk_cleanup
from motion_detection import motion_detection
from datetime import datetime

# 🔥 Configure logging for debugging & monitoring
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 📌 Global Constants
SCREEN_WIDTH, SCREEN_HEIGHT = 1914, 1045
RESIZED_WIDTH, RESIZED_HEIGHT = 224, 224
SAVE_DIR = 'F:/FYP2/data'
FRAME_BUFFER_SIZE = 500
MAX_MEMORY_PERCENT = 80
FRAME_QUEUE_SIZE = 20
PROCESSED_QUEUE_SIZE = 20
MOTION_THRESHOLD = 500  # Lowered threshold to capture more frames

# 🎯 Data Collection Settings
MIN_FRAMES_PER_ACTION = 1000  # Minimum frames to collect per action
ACTION_COUNTS = {
    'forward': 0,
    'backward': 0,
    'left': 0,
    'right': 0,
    'forward_left': 0,
    'forward_right': 0,
    'backward_left': 0,
    'backward_right': 0,
    'stop': 0
}

# 🏁 Ensure save directory exists
os.makedirs(SAVE_DIR, exist_ok=True)

# 🔄 Find next available dataset index
def get_next_dataset_index():
    starting_value = 1
    while os.path.exists(os.path.join(SAVE_DIR, f'training_data-{starting_value}.npz')):
        starting_value += 1
    return starting_value

# 🎮 Enhanced key mappings for training labels
key_map = {
    'W': {'output': [1, 0, 0, 0, 0, 0, 0, 0, 0], 'description': 'forward', 'count': 0},
    'S': {'output': [0, 1, 0, 0, 0, 0, 0, 0, 0], 'description': 'backward', 'count': 0},
    'A': {'output': [0, 0, 1, 0, 0, 0, 0, 0, 0], 'description': 'left', 'count': 0},
    'D': {'output': [0, 0, 0, 1, 0, 0, 0, 0, 0], 'description': 'right', 'count': 0},
    'WA': {'output': [0, 0, 0, 0, 1, 0, 0, 0, 0], 'description': 'forward_left', 'count': 0},
    'WD': {'output': [0, 0, 0, 0, 0, 1, 0, 0, 0], 'description': 'forward_right', 'count': 0},
    'SA': {'output': [0, 0, 0, 0, 0, 0, 1, 0, 0], 'description': 'backward_left', 'count': 0},
    'SD': {'output': [0, 0, 0, 0, 0, 0, 0, 1, 0], 'description': 'backward_right', 'count': 0},
    'NK': {'output': [0, 0, 0, 0, 0, 0, 0, 0, 1], 'description': 'stop', 'count': 0}
}

def keys_to_output(keys):
    """Convert pressed keys to a multi-hot encoded label with action tracking."""
    key_str = ''.join(sorted(keys))
    if key_str in key_map:
        key_map[key_str]['count'] += 1
        return key_map[key_str]['output'], key_map[key_str]['description']
    key_map['NK']['count'] += 1
    return key_map['NK']['output'], key_map['NK']['description']

def print_action_stats():
    """Print current action collection statistics."""
    total = sum(action['count'] for action in key_map.values())
    print("\nAction Collection Statistics:")
    print("-" * 40)
    for action, data in key_map.items():
        percentage = (data['count'] / total * 100) if total > 0 else 0
        print(f"{data['description']}: {data['count']} frames ({percentage:.1f}%)")
    print("-" * 40)

def validate_frame(frame):
    """Validate frame quality."""
    if frame is None or frame.size == 0:
        return False
    
    # Check brightness
    brightness = np.mean(frame)
    if brightness < 30 or brightness > 220:
        return False
    
    # Check for motion blur
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 100:
        return False
    
    return True

def save_dataset(screens, outputs, file_name, metadata):
    """Save dataset with metadata."""
    try:
        np.savez_compressed(
            file_name,
            screens=screens,
            outputs=outputs,
            metadata=metadata
        )
        logger.info(f"Saved dataset to {file_name}")
        logger.info(f"Metadata: {metadata}")
    except Exception as e:
        logger.error(f"Error saving dataset: {e}")

# 🚀 Frame processing function (runs in a separate thread)
def process_frame(frame_queue, processed_queue, stop_event):
    """Enhanced frame processing with better motion detection."""
    frame_buffer = []
    last_valid_frame = None

    while not stop_event.is_set():
        try:
            screen = frame_queue.get(timeout=0.1)
            if screen is None:
                processed_queue.put(None)
                break

            # Resize and convert to RGB
            screen = cv2.resize(screen, (RESIZED_WIDTH, RESIZED_HEIGHT))
            screen = cv2.cvtColor(screen, cv2.COLOR_BGR2RGB)
            
            # Enhanced frame validation
            if validate_frame(screen):
                frame_buffer.append(screen)
                last_valid_frame = screen

            # Motion detection with 3-frame buffer
            if len(frame_buffer) == 3:
                delta_count, _ = motion_detection(frame_buffer[0], frame_buffer[1], frame_buffer[2])
                # Lower threshold for turning and stopping actions
                if delta_count > MOTION_THRESHOLD or any(key in key_check() for key in ['A', 'D', 'S']):
                    try:
                        processed_queue.put_nowait((frame_buffer[1], delta_count))
                    except Full:
                        logger.warning("Processed queue full, skipping frame")
                frame_buffer.pop(0)

            frame_queue.task_done()
        except Empty:
            time.sleep(0.01)
        except Exception as e:
            logger.error(f"Error in process_frame: {e}")
            break

# 🔄 Signal handler for graceful shutdown
def signal_handler(sig, frame, stop_event, frame_queue, preprocess_thread):
    logger.info("🔴 Ctrl+C detected! Stopping all threads...")
    stop_event.set()
    frame_queue.put(None)  # Exit signal
    if preprocess_thread.is_alive():
        preprocess_thread.join(timeout=2)
    gk_cleanup()
    gs_cleanup()
    sys.exit(0)

def main():
    file_index = get_next_dataset_index()
    file_name = os.path.join(SAVE_DIR, f'training_data-{file_index}.npz')

    # 🎬 Start countdown
    for i in range(3, 0, -1):
        logger.info(f"Starting in {i}...")
        time.sleep(1)

    # ✅ Multi-threaded frame processing setup
    frame_queue = Queue(maxsize=FRAME_QUEUE_SIZE)
    processed_queue = Queue(maxsize=PROCESSED_QUEUE_SIZE)
    stop_event = threading.Event()

    preprocess_thread = threading.Thread(target=process_frame, args=(frame_queue, processed_queue, stop_event))
    preprocess_thread.daemon = True
    preprocess_thread.start()

    # ⛔ Attach signal handler for Ctrl+C
    signal.signal(signal.SIGINT, lambda sig, frame: signal_handler(sig, frame, stop_event, frame_queue, preprocess_thread))

    # 🎥 Data collection
    screens, outputs = [], []
    last_time, paused = time.time(), False

    logger.info("🚀 STARTING! Controls:")
    logger.info("- Press 'Q' to quit")
    logger.info("- Press 'T' to pause/unpause")
    logger.info("- Press 'S' to show action statistics")
    logger.info("Collect data for ALL actions, especially turns and stops!")

    try:
        while True:
            if not paused:
                screen = grab_screen(region=(0, 40, SCREEN_WIDTH, SCREEN_HEIGHT + 40))
                if screen is not None and screen.size > 0:
                    try:
                        frame_queue.put_nowait(screen)
                    except Full:
                        continue

                try:
                    processed_data = processed_queue.get(timeout=0.1)
                    if processed_data is not None:
                        processed_screen, motion_value = processed_data
                        keys = key_check()
                        output, action_desc = keys_to_output(keys)
                        
                        screens.append(processed_screen)
                        outputs.append(output)

                        # Save when buffer is full
                        if len(screens) >= FRAME_BUFFER_SIZE:
                            file_index = get_next_dataset_index()
                            file_name = os.path.join(SAVE_DIR, f'training_data-{file_index}.npz')
                            
                            metadata = {
                                'timestamp': datetime.now().isoformat(),
                                'frame_count': len(screens),
                                'action_distribution': {k: v['count'] for k, v in key_map.items()}
                            }
                            
                            save_dataset(screens, outputs, file_name, metadata)
                            screens, outputs = [], []
                            print_action_stats()

                except Empty:
                    continue

            # Handle user input
            keys = key_check()
            if 'T' in keys:
                paused = not paused
                logger.info("⏸ Paused" if paused else "▶ Resumed")
                time.sleep(1)
            if 'Q' in keys:
                logger.info("🔚 Exiting...")
                if screens:
                    file_index = get_next_dataset_index()
                    file_name = os.path.join(SAVE_DIR, f'training_data-{file_index}.npz')
                    save_dataset(screens, outputs, file_name, {
                        'timestamp': datetime.now().isoformat(),
                        'frame_count': len(screens),
                        'action_distribution': {k: v['count'] for k, v in key_map.items()}
                    })
                break
            if 'S' in keys:
                print_action_stats()
                time.sleep(1)

            time.sleep(0.05)

    except KeyboardInterrupt:
        logger.info("🛑 Forced exit via Ctrl+C")
    finally:
        stop_event.set()
        frame_queue.put(None)
        if preprocess_thread.is_alive():
            preprocess_thread.join(timeout=2)
        gk_cleanup()
        gs_cleanup()
        print_action_stats()
        logger.info("✅ Cleanup complete. Goodbye!")

if __name__ == "__main__":
    main()
