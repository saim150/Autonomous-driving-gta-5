import cv2
import numpy as np

def motion_detection(t_minus, t_now, t_plus):
    """
    Detect motion between three consecutive frames.
    
    Args:
        t_minus: Previous frame
        t_now: Current frame
        t_plus: Next frame
    
    Returns:
        delta_count: Number of pixels that changed
        motion_mask: Binary mask showing where motion occurred
    """
    # Convert frames to grayscale
    t_minus_gray = cv2.cvtColor(t_minus, cv2.COLOR_RGB2GRAY)
    t_now_gray = cv2.cvtColor(t_now, cv2.COLOR_RGB2GRAY)
    t_plus_gray = cv2.cvtColor(t_plus, cv2.COLOR_RGB2GRAY)
    
    # Calculate differences between frames
    delta1 = cv2.absdiff(t_now_gray, t_minus_gray)
    delta2 = cv2.absdiff(t_plus_gray, t_now_gray)
    
    # Combine differences
    delta = cv2.bitwise_and(delta1, delta2)
    
    # Apply threshold
    thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
    
    # Apply morphological operations to reduce noise
    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # Count number of pixels that changed
    delta_count = np.sum(thresh > 0)
    
    return delta_count, thresh

def detect_motion(prev_frame, current_frame, next_frame, motion_threshold=20, resize_dim=(128, 128)):
    """
    Detects motion by comparing three frames using adaptive thresholding.
    
    Args:
        prev_frame, current_frame, next_frame: Consecutive RGB frames.
        motion_threshold: Minimum pixel intensity difference for motion.
        resize_dim: Target frame size for motion detection.

    Returns:
        motion_pixel_count (int): Number of detected motion pixels.
        blended_frame (numpy.ndarray): Visualization frame (RGB).
    """
    # Resize frames for consistency
    prev_frame = cv2.resize(prev_frame, resize_dim, interpolation=cv2.INTER_AREA)
    current_frame = cv2.resize(current_frame, resize_dim, interpolation=cv2.INTER_AREA)
    next_frame = cv2.resize(next_frame, resize_dim, interpolation=cv2.INTER_AREA)

    # Compute motion difference
    motion_mask = motion_detection(prev_frame, current_frame, next_frame)[1]

    # Apply adaptive thresholding
    motion_mask = cv2.adaptiveThreshold(motion_mask, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, 15, 4)
    
    # Remove noise with morphological operations
    kernel = np.ones((3, 3), np.uint8)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # Count nonzero pixels (motion)
    motion_pixel_count = cv2.countNonZero(motion_mask)

    # Blend motion mask onto the original frame for visualization
    normalized_mask = cv2.normalize(motion_mask, None, 0, 255, cv2.NORM_MINMAX)
    blended_frame = cv2.addWeighted(current_frame, 1.0, cv2.cvtColor(normalized_mask, cv2.COLOR_GRAY2RGB), 0.6, 0)

    return motion_pixel_count, blended_frame

if __name__ == "__main__":
    from grabscreen import grab_screen

    print("Running motion detection test (press any key to exit)...")
    
    try:
        # Capture three consecutive frames from the game window
        prev_frame = grab_screen(region=(0, 40, 1914, 1085))
        current_frame = grab_screen(region=(0, 40, 1914, 1085))
        next_frame = grab_screen(region=(0, 40, 1914, 1085))

        # Detect motion
        motion_count, output_frame = detect_motion(prev_frame, current_frame, next_frame)

        print(f"Motion detected: {motion_count} pixels")

        # Display results
        cv2.imshow('Motion Detection', cv2.resize(output_frame, (960, 540)))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    except Exception as e:
        print(f"Error in motion detection: {e}")
    
    finally:
        from grabscreen import cleanup
        cleanup()
