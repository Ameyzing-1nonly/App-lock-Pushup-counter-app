import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import numpy as np
from collections import deque
import math

# =========================
# Configuration
# =========================
class Config:
    THRESHOLD_DOWN = 0.12
    THRESHOLD_UP = 0.06
    DEBOUNCE_FRAMES = 3
    CALIBRATION_FRAMES = 15
    CALIBRATION_STABILITY = 0.03
    MIN_BODY_HEIGHT = 0.1
    MAX_BODY_HEIGHT = 0.7
    SMOOTHING_WINDOW = 4

config = Config()

# =========================
# Initialize MediaPipe
# =========================
model_path = r"C:\Users\User\push_up_app\pose_landmarker_full.task"
detector = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1
    )
)

# =========================
# Initialize Camera
# =========================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# =========================
# Tracker
# =========================
class Tracker:
    def __init__(self):
        self.state = "CALIBRATING"
        self.count = 0
        self.baseline_y = None
        self.calibration_samples = []
        self.position_buffer = deque(maxlen=config.SMOOTHING_WINDOW)
        self.down_counter = 0
        self.up_counter = 0
        self.streak = 0
        self.best_streak = 0
        self.last_rep_time = 0
        
    def reset(self):
        self.count = 0
        self.state = "UP"
        self.down_counter = 0
        self.up_counter = 0
        self.streak = 0
        self.last_rep_time = time.time()
        
    def recalibrate(self):
        self.baseline_y = None
        self.calibration_samples = []
        self.state = "CALIBRATING"

tracker = Tracker()

# Landmark indices
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, NOSE = 11, 12, 23, 24, 0

# =========================
# Epic Motivational Messages (Milestones Only)
# =========================
MILESTONE_MESSAGES = {
    5: "HALFWAY TO GREATNESS!",
    10: "DOUBLE DIGITS! LEGEND!",
    15: "15 REPS! UNSTOPPABLE!",
    20: "TWENTY! YOU'RE INSANE!",
    25: "QUARTER CENTURY! WOW!",
    30: "30 REPS! SUPERHUMAN!",
    40: "FORTY! ABSOLUTE BEAST!",
    50: "HALF CENTURY! UNREAL!",
    75: "75 REPS! HALL OF FAME!",
    100: "CENTURY! LEGENDARY!"
}

# =========================
# Optimized Helper Functions
# =========================
def get_body_center_y(lm):
    return (lm[L_SHOULDER].y + lm[R_SHOULDER].y) * 0.5

def get_body_height(lm):
    return abs(get_body_center_y(lm) - (lm[L_HIP].y + lm[R_HIP].y) * 0.5)

def draw_ui(frame, tracker, depth_ratio, fps):
    h, w = frame.shape[:2]
    
    # === MASSIVE COUNTER ===
    count_str = str(tracker.count)
    font_scale = 3.5
    thickness = 6
    (tw, th), _ = cv2.getTextSize(count_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cx, cy = (w - tw) // 2, 110
    
    # Glow effect
    cv2.putText(frame, count_str, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 80, 0), thickness + 6)
    cv2.putText(frame, count_str, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
    
    # === STATE ===
    if tracker.state == "CALIBRATING":
        state_text, color = "GET READY!", (0, 255, 255)
    elif tracker.state == "UP":
        state_text, color = "UP", (0, 255, 0)
    else:
        state_text, color = "DOWN", (0, 165, 255)
    
    cv2.putText(frame, state_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    
    # === STREAK (if > 2) ===
    if tracker.streak > 2:
        cv2.putText(frame, f"STREAK: {tracker.streak}!", (w - 250, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 255), 2)
    
    # === MOTIVATIONAL MESSAGE (Only at milestones) ===
    elapsed = time.time() - tracker.last_rep_time
    if tracker.count > 0 and elapsed < 1.5 and tracker.count in MILESTONE_MESSAGES:
        msg = MILESTONE_MESSAGES[tracker.count]
        msg_color = (0, 255, 255)  # Cyan for milestones
        msg_scale = 1.5
        
        # Fade effect
        alpha = max(0, 1 - (elapsed / 1.5))
        fade_color = tuple(int(c * alpha) for c in msg_color)
        
        (mw, mh), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, msg_scale, 3)
        mx = (w - mw) // 2
        my = h // 2
        
        # Bigger bounce effect for milestones
        bounce = int(abs(math.sin(elapsed * 8)) * 15)
        cv2.putText(frame, msg, (mx, my - bounce), cv2.FONT_HERSHEY_SIMPLEX, msg_scale, fade_color, 3)
    
    # === CIRCULAR DEPTH METER ===
    if tracker.baseline_y is not None and tracker.state != "CALIBRATING":
        cx, cy = w - 100, h - 100
        outer_r, inner_r = 70, 50
        
        fill_ratio = min(depth_ratio / config.THRESHOLD_DOWN, 1.0)
        fill_angle = int(270 * fill_ratio)
        
        # Background
        cv2.circle(frame, (cx, cy), outer_r, (30, 30, 30), -1)
        cv2.circle(frame, (cx, cy), inner_r, (20, 20, 20), -1)
        
        # Arc segments with gradient
        for i in range(27):
            if i * 10 < fill_angle:
                progress = i / 27
                if progress < 0.33:
                    color = (0, 255, int(255 * progress * 3))
                elif progress < 0.66:
                    color = (0, int(255 * (1 - (progress - 0.33) * 3)), 255)
                else:
                    color = (0, int(165 * (1 - (progress - 0.66) * 3)), 255)
                
                cv2.ellipse(frame, (cx, cy), (outer_r, outer_r), 0, 
                           -135 + i * 10, -135 + (i + 1) * 10, color, 10)
        
        # Target marker
        angle_rad = math.radians(-135 + 270)
        tx1 = int(cx + (inner_r - 5) * math.cos(angle_rad))
        ty1 = int(cy + (inner_r - 5) * math.sin(angle_rad))
        tx2 = int(cx + (outer_r + 5) * math.cos(angle_rad))
        ty2 = int(cy + (outer_r + 5) * math.sin(angle_rad))
        cv2.line(frame, (tx1, ty1), (tx2, ty2), (255, 255, 255), 3)
        
        # Percentage
        percent = int(fill_ratio * 100)
        (pw, ph), _ = cv2.getTextSize(f"{percent}%", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.putText(frame, f"{percent}%", (cx - pw // 2, cy + ph // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        cv2.putText(frame, "DEPTH", (cx - 30, cy + outer_r + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Pulse at target
        if fill_ratio >= 0.95:
            pulse = int(abs(math.sin(time.time() * 10)) * 15)
            cv2.circle(frame, (cx, cy), outer_r + 5 + pulse, (0, 255, 255), 2)
    
    # === CONTROLS ===
    cv2.putText(frame, "Q: Quit  |  R: Reset  |  C: Recalibrate", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    # FPS
    cv2.putText(frame, f"{fps:.0f} FPS", (w - 80, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

# =========================
# Main Loop
# =========================
print("PUSH-UP COUNTER - BEAT PROCRASTINATION MODE")
print("Position yourself and let's go!")

start_time = time.time()
frame_times = deque(maxlen=30)

while True:
    frame_start = time.time()
    
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    
    # Pose detection
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, 
                        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = detector.detect_for_video(mp_image, int((time.time() - start_time) * 1000))

    depth_ratio = 0

    if result.pose_landmarks:
        lm = result.pose_landmarks[0]
        body_height = get_body_height(lm)
        
        if body_height < config.MIN_BODY_HEIGHT:
            cv2.putText(frame, "Move closer!", (w//2 - 100, h//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        elif body_height > config.MAX_BODY_HEIGHT:
            cv2.putText(frame, "Step back!", (w//2 - 100, h//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        else:
            current_y = get_body_center_y(lm)
            tracker.position_buffer.append(current_y)
            smoothed_y = np.mean(tracker.position_buffer)
            
            # CALIBRATION
            if tracker.state == "CALIBRATING":
                tracker.calibration_samples.append(smoothed_y)
                progress = len(tracker.calibration_samples)
                
                if progress >= config.CALIBRATION_FRAMES:
                    if np.var(tracker.calibration_samples) < config.CALIBRATION_STABILITY:
                        tracker.baseline_y = np.mean(tracker.calibration_samples)
                        tracker.state = "UP"
                        tracker.last_rep_time = time.time()
                        print("Calibrated! START!")
                    else:
                        tracker.calibration_samples = []
                
                prog_pct = int((progress / config.CALIBRATION_FRAMES) * 100)
                cv2.putText(frame, f"CALIBRATING {prog_pct}%", (w//2 - 180, h//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                cv2.putText(frame, "Stand ready, arms straight!", (w//2 - 180, h//2 + 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # DETECTION
            elif tracker.baseline_y is not None:
                depth_ratio = (smoothed_y - tracker.baseline_y) / body_height
                current_time = time.time()
                
                if depth_ratio > config.THRESHOLD_DOWN:
                    tracker.down_counter += 1
                    tracker.up_counter = 0
                    if tracker.state == "UP" and tracker.down_counter >= config.DEBOUNCE_FRAMES:
                        tracker.state = "DOWN"
                        tracker.down_counter = 0
                
                elif depth_ratio < config.THRESHOLD_UP:
                    tracker.up_counter += 1
                    tracker.down_counter = 0
                    if tracker.state == "DOWN" and tracker.up_counter >= config.DEBOUNCE_FRAMES:
                        tracker.state = "UP"
                        tracker.count += 1
                        tracker.last_rep_time = current_time
                        tracker.up_counter = 0
                        
                        if current_time - tracker.last_rep_time < 3.0:
                            tracker.streak += 1
                            tracker.best_streak = max(tracker.best_streak, tracker.streak)
                        else:
                            tracker.streak = 1
                        
                        print(f"Rep #{tracker.count}!")
                else:
                    tracker.down_counter = max(0, tracker.down_counter - 1)
                    tracker.up_counter = max(0, tracker.up_counter - 1)
            
            # VISUALIZATION
            pt1 = (int(lm[L_SHOULDER].x * w), int(lm[L_SHOULDER].y * h))
            pt2 = (int(lm[R_SHOULDER].x * w), int(lm[R_SHOULDER].y * h))
            color = (0, 255, 0) if tracker.state == "UP" else (0, 165, 255)
            cv2.line(frame, pt1, pt2, color, 4)
            
            for idx in [L_SHOULDER, R_SHOULDER, NOSE]:
                x, y = int(lm[idx].x * w), int(lm[idx].y * h)
                cv2.circle(frame, (x, y), 10, color, -1)
                cv2.circle(frame, (x, y), 12, (255, 255, 255), 2)
            
            if tracker.baseline_y and tracker.state != "CALIBRATING":
                baseline_y = int(tracker.baseline_y * h)
                cv2.line(frame, (50, baseline_y), (w-50, baseline_y), (80, 80, 80), 1)
    
    # FPS
    frame_times.append(time.time() - frame_start)
    fps = 1.0 / np.mean(frame_times)
    
    draw_ui(frame, tracker, depth_ratio, fps)
    cv2.imshow("Push-Up Counter Pro", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        tracker.reset()
        print("Reset!")
    elif key == ord('c'):
        tracker.recalibrate()
        print("Recalibrating...")

cap.release()
cv2.destroyAllWindows()

print(f"\nSESSION COMPLETE!")
print(f"Total: {tracker.count} reps")
print(f"Best streak: {tracker.best_streak}")
print("Great work!")