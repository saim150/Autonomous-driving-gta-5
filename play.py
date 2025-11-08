import cv2
import time
import random
import numpy as np
import os
import threading
import tensorflow as tf
from queue import Queue, Empty
from collections import deque
from statistics import mean
from grabscreen import grab_screen
from getkeys import key_check
from motion_detection import motion_detection
import win32gui
from pynput.keyboard import Controller
import signal
import sys
from datetime import datetime

# TensorFlow Optimization
tf.config.threading.set_intra_op_parallelism_threads(12)
tf.config.threading.set_inter_op_parallelism_threads(6)
tf.config.optimizer.set_jit(True)

# Game and Model Configurations
GAME_WIDTH, GAME_HEIGHT = 1914, 1045
WIDTH, HEIGHT = 224, 224
MODEL_PATH = 'F:/FYP2/models/sentnet_color_2d.keras'

# Data Collection Configuration
COLLECT_DATA = False  # Set to True to collect training data
DATA_DIR = 'F:/FYP2/training_data'
if COLLECT_DATA and not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# Enhanced Configuration
MOTION_THRESHOLD = 800
LOG_LEN = 25
motion_log = deque(maxlen=LOG_LEN)
CONFIDENCE_THRESHOLD = 0.3
TURNING_CONFIDENCE_THRESHOLD = 0.35  # Lowered for more responsive turns
ACTION_DURATION = 0.3
KEY_PRESS_INTERVAL = 0.05
STUCK_RECOVERY_DURATION = 0.3
OBSTACLE_DETECTION_THRESHOLD = 0.7

# Turning Configuration
TURN_DURATION = 0.4  # Duration for turning actions
SHARP_TURN_DURATION = 0.6  # Duration for sharp turns
TURN_COOLDOWN = 0.3  # Reduced cooldown for more responsive turns
last_turn_time = 0
last_turn_direction = None
consecutive_turns = 0
MAX_CONSECUTIVE_TURNS = 3

# Stability Configuration
STABILITY_WINDOW = 10  # Number of frames to consider for stability
STABILITY_THRESHOLD = 0.3  # Maximum allowed variation in predictions
last_predictions = deque(maxlen=STABILITY_WINDOW)

# Global variables for control
running = True
paused = False
current_keys = set()

# Actions with enhanced turning weights
ACTIONS = ['forward', 'left', 'right', 'stop', 'forward_left', 'forward_right', 'backward', 'backward_left', 'backward_right']
ACTION_WEIGHTS = [1.2, 1.5, 1.5, 1.2, 1.6, 1.6, 1.1, 1.1, 1.1]  # Increased weights for turning actions

# Initialize keyboard controller
keyboard = Controller()

def signal_handler(signum, frame):
    """Handle Ctrl+C signal for graceful shutdown."""
    global running
    print("\nCtrl+C detected! Shutting down gracefully...")
    running = False
    release_all_keys()
    sys.exit(0)

# Register the signal handler
signal.signal(signal.SIGINT, signal_handler)

# Load Model with Error Handling
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f'Model file {MODEL_PATH} not found!')

model = tf.keras.models.load_model(MODEL_PATH)
print(f'Loaded model from {MODEL_PATH}')

if model.output_shape[-1] != len(ACTIONS):
    raise ValueError(f"Model output ({model.output_shape[-1]}) does not match expected actions ({len(ACTIONS)})")

def detect_obstacle(frame):
    """Detect obstacles in the frame using motion detection and color analysis."""
    # Convert frame to HSV for better color detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    
    # Define color ranges for common obstacles (cars, walls, etc.)
    lower_red = np.array([0, 100, 100])
    upper_red = np.array([10, 255, 255])
    lower_blue = np.array([100, 100, 100])
    upper_blue = np.array([130, 255, 255])
    
    # Create masks for different colors
    red_mask = cv2.inRange(hsv, lower_red, upper_red)
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Combine masks
    combined_mask = cv2.bitwise_or(red_mask, blue_mask)
    
    # Check the bottom third of the image for obstacles
    bottom_third = combined_mask[HEIGHT*2//3:, :]
    obstacle_ratio = np.sum(bottom_third > 0) / (bottom_third.shape[0] * bottom_third.shape[1])
    
    return obstacle_ratio > OBSTACLE_DETECTION_THRESHOLD

def should_turn(action, confidence, current_time):
    """Enhanced turn decision making."""
    global last_turn_time, last_turn_direction, consecutive_turns
    
    # Check if enough time has passed since last turn
    if current_time - last_turn_time < TURN_COOLDOWN:
        return False
    
    # Check if we're making too many consecutive turns
    if action == last_turn_direction and consecutive_turns >= MAX_CONSECUTIVE_TURNS:
        print("Too many consecutive turns, forcing forward movement")
        return False
    
    # Update turn tracking
    if action == last_turn_direction:
        consecutive_turns += 1
    else:
        consecutive_turns = 1
        last_turn_direction = action
    
    last_turn_time = current_time
    return True

def get_turn_duration(action, confidence):
    """Determine turn duration based on action and confidence."""
    if action in ['forward_left', 'forward_right']:
        return SHARP_TURN_DURATION if confidence > 0.6 else TURN_DURATION
    return TURN_DURATION

def save_training_data(frame, action, confidence):
    """Save training data with timestamp and metadata."""
    if not COLLECT_DATA:
        return
        
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    frame_path = os.path.join(DATA_DIR, f"frame_{timestamp}.jpg")
    metadata_path = os.path.join(DATA_DIR, f"frame_{timestamp}.txt")
    
    # Save frame
    cv2.imwrite(frame_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    
    # Save metadata
    with open(metadata_path, 'w') as f:
        f.write(f"action={action}\n")
        f.write(f"confidence={confidence}\n")
        f.write(f"timestamp={timestamp}\n")

def check_stability(prediction):
    """Check if the model's predictions are stable."""
    last_predictions.append(prediction)
    if len(last_predictions) < STABILITY_WINDOW:
        return True
        
    # Calculate variation in predictions
    variations = []
    for i in range(1, len(last_predictions)):
        variation = np.abs(last_predictions[i] - last_predictions[i-1])
        variations.append(np.mean(variation))
    
    return np.mean(variations) < STABILITY_THRESHOLD

def predict_with_confidence(model, frame, confidence_threshold=CONFIDENCE_THRESHOLD):
    """Enhanced prediction with better turn handling."""
    prediction = model.predict(frame.reshape(1, WIDTH, HEIGHT, 3), verbose=0)[0]
    weighted_prediction = prediction * np.array(ACTION_WEIGHTS)
    
    # Check for obstacles
    if detect_obstacle(frame):
        print("Obstacle detected! Stopping...")
        return 3, 1.0  # Return 'stop' action with high confidence
    
    max_prob = np.max(weighted_prediction)
    action_idx = np.argmax(weighted_prediction)
    chosen_action = ACTIONS[action_idx]
    
    print(f"Raw prediction: {prediction}")
    print(f"Weighted prediction: {weighted_prediction}")
    print(f"Max probability: {max_prob:.3f}")
    print(f"Chosen action: {chosen_action}")
    
    current_time = time.time()
    
    # Handle turning actions with enhanced logic
    if chosen_action in ['left', 'right', 'forward_left', 'forward_right']:
        if max_prob >= TURNING_CONFIDENCE_THRESHOLD and should_turn(chosen_action, max_prob, current_time):
            print(f"Executing turn: {chosen_action} with confidence {max_prob:.3f}")
            return action_idx, max_prob
        else:
            print(f"Turn not executed - confidence: {max_prob:.3f}, cooldown: {current_time - last_turn_time:.2f}s")
            return 0, max_prob
    
    # For non-turning actions
    if max_prob >= confidence_threshold:
        if COLLECT_DATA:
            save_training_data(frame, chosen_action, max_prob)
        return action_idx, max_prob
    else:
        print(f"Low confidence ({max_prob:.3f}), defaulting to forward")
        return 0, max_prob

def set_game_focus():
    """Set focus to the GTA 5 window."""
    hwnd = win32gui.FindWindow(None, "Grand Theft Auto V")
    if hwnd:
        win32gui.SetForegroundWindow(hwnd)
        return True
    print("GTA 5 window not found!")
    return False

def release_all_keys():
    """Release all movement keys."""
    global current_keys
    for key in current_keys:
        keyboard.release(key)
    current_keys.clear()

def press_key(key, duration=ACTION_DURATION):
    """Enhanced key press with duration control."""
    if set_game_focus():
        release_all_keys()
        keyboard.press(key)
        current_keys.add(key)
        print(f"Pressed key: {key} for {duration:.2f} seconds")
        time.sleep(duration)

def press_multiple_keys(keys, duration=ACTION_DURATION):
    """Enhanced multiple key press with duration control."""
    if set_game_focus():
        release_all_keys()
        for key in keys:
            keyboard.press(key)
            current_keys.add(key)
        print(f"Pressed keys: {keys} for {duration:.2f} seconds")
        time.sleep(duration)

ACTION_FUNCTIONS = {
    'forward': lambda: press_key('w'),
    'left': lambda: press_key('a'),
    'right': lambda: press_key('d'),
    'stop': lambda: release_all_keys(),
    'forward_left': lambda: press_multiple_keys(['w', 'a']),
    'forward_right': lambda: press_multiple_keys(['w', 'd']),
    'backward': lambda: press_key('s'),
    'backward_left': lambda: press_multiple_keys(['s', 'a']),
    'backward_right': lambda: press_multiple_keys(['s', 'd'])
}

def process_frame(frame_queue, processed_queue, motion_queue):
    """Preprocess frames before passing them to the model."""
    while running:
        try:
            screen = frame_queue.get(timeout=1)
            if screen is None:
                processed_queue.put(None)
                motion_queue.put(None)
                break

            screen = cv2.cvtColor(screen, cv2.COLOR_BGR2RGB)
            screen_resized = cv2.resize(screen, (WIDTH, HEIGHT))
            
            motion_queue.put(screen_resized.copy())
            processed_queue.put(screen_resized.astype(np.float32) / 255.0)
            
            frame_queue.task_done()
        except Empty:
            continue
        except Exception as e:
            print(f"Error in process_frame: {e}")
            continue

def main():
    global running, paused
    
    # Startup countdown
    for i in range(3, 0, -1):
        print(f"Starting in {i}...")
        time.sleep(1)

    print("Ensure GTA 5 is in free roam mode. Press any key in game to continue...")
    print("Controls:")
    print("- Press 'P' to pause/unpause")
    print("- Press 'Q' to quit")
    print("- Press Ctrl+C to force stop")
    time.sleep(5)

    frame_queue = Queue(maxsize=5)
    processed_queue = Queue(maxsize=5)
    motion_queue = Queue(maxsize=5)

    # Start processing thread
    preprocess_thread = threading.Thread(target=process_frame, args=(frame_queue, processed_queue, motion_queue))
    preprocess_thread.daemon = True
    preprocess_thread.start()

    last_time = time.time()
    last_action = 'forward'
    
    # Initialize motion detection frames
    initial_screen = grab_screen(region=(0, 40, GAME_WIDTH, GAME_HEIGHT + 40))
    initial_screen = cv2.cvtColor(initial_screen, cv2.COLOR_BGR2RGB)
    prev_frame = cv2.resize(initial_screen, (WIDTH, HEIGHT))
    
    t_minus, t_now, t_plus = prev_frame, prev_frame, prev_frame

    print("Starting autonomous driving...")
    while running:
        try:
            # Check for pause/unpause
            keys = key_check()
            if 'P' in keys:
                paused = not paused
                print("Unpaused!" if not paused else "Pausing!")
                if paused:
                    release_all_keys()
                time.sleep(0.5)
            if 'Q' in keys:
                print("Quitting!")
                running = False
                release_all_keys()
                break

            if not paused:
                screen = grab_screen(region=(0, 40, GAME_WIDTH, GAME_HEIGHT + 40))
                if screen is None:
                    print("Failed to capture screen!")
                    continue
                    
                frame_queue.put(screen)

                try:
                    processed_screen = processed_queue.get(timeout=1)
                    motion_screen = motion_queue.get(timeout=1)
                    
                    # Motion detection
                    delta_count, _ = motion_detection(t_minus, t_now, t_plus)
                    t_minus, t_now, t_plus = t_now, t_plus, motion_screen

                    # Enhanced Model Prediction with confidence
                    action_idx, confidence = predict_with_confidence(model, processed_screen)
                    chosen_action = ACTIONS[action_idx]
                    
                    print(f"Chosen action: {chosen_action} with confidence: {confidence:.3f}")
                    
                    # Execute Action with proper duration
                    if chosen_action in ['forward_left', 'forward_right']:
                        duration = get_turn_duration(chosen_action, confidence)
                        if chosen_action == 'forward_left':
                            press_multiple_keys(['w', 'a'], duration)
                        else:
                            press_multiple_keys(['w', 'd'], duration)
                    else:
                        ACTION_FUNCTIONS[chosen_action]()
                    
                    last_action = chosen_action
                    motion_log.append(delta_count)

                    # Performance & Motion Logging
                    loop_time = round(time.time() - last_time, 3)
                    motion_avg = round(mean(motion_log), 3)
                    print(f'Loop: {loop_time}s | Motion: {motion_avg} | Action: {chosen_action} | Confidence: {confidence:.2f}')

                    # Enhanced Stuck Detection & Recovery
                    if motion_avg < MOTION_THRESHOLD and len(motion_log) >= LOG_LEN:
                        print("STUCK DETECTED! Executing recovery maneuver...")
                        release_all_keys()
                        time.sleep(0.1)
                        ACTION_FUNCTIONS['backward']()
                        time.sleep(STUCK_RECOVERY_DURATION)
                        ACTION_FUNCTIONS['forward']()
                        time.sleep(STUCK_RECOVERY_DURATION)
                        motion_log.clear()

                    last_time = time.time()
                    processed_queue.task_done()
                    motion_queue.task_done()
                except Empty:
                    print("Timeout waiting for processed frame, skipping...")
                    continue

            time.sleep(KEY_PRESS_INTERVAL)

        except Exception as e:
            print(f"Error occurred: {e}")
            running = False
            break

    # Graceful Exit
    print("Shutting down...")
    release_all_keys()
    frame_queue.put(None)
    preprocess_thread.join(timeout=2)
    print("Shutdown complete!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCtrl+C detected! Shutting down...")
        release_all_keys()
        sys.exit(0)
