import cv2
import numpy as np
import torch
from ultralytics import YOLO
import time
import math

# ================= ROBOT CONTROLLER =================
from robot_new_2 import RobotArm

# =====================================================
# ===================== CONFIG ========================
# =====================================================

CAMERA_ID = 0

# ----- ArUco -----
DICT_TYPE = cv2.aruco.DICT_4X4_1000

ARUCO_WORLD_CM = {
    0:   (1.0, 1.0),      # top-left
    100: (28.7, 1.0),     # top-right
    110: (28.7, 20.0),    # bottom-right
    10:  (1.0, 20.0),     # bottom-left
}

# ----- Robot motion parameters -----
Z_OFFSET          = 31.5       # base servo → top edge of paper
BOX_DEPTH         = 6.0
HOVER_HEIGHT      = 20.0       # cm above table — safe approach height
PRE_GRAB_HEIGHT   = 7.5        # just above object
GRAB_HEIGHT       = 3.0        # when closing gripper
LIFT_HEIGHT       = 12.0       # height after picking

HOME_BASE    = 10
HOME_SHOULDER = 60
HOME_ELBOW   = 24

GRIP_OPEN    = 35
GRIP_CLOSE   = 80              # adjust depending on your servo & object

STEPS_SMOOTH = 12              # motion smoothing steps

# ----- YOLO -----
MODEL_PATH = r"D:\Personal\DENSO_Project\project\DENSO\best_1.pt"
CONF_THRES    = 0.40
CONF_TRIGGER  = 0.65
STABLE_FRAMES = 7

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================================
# ===================== UTILS =========================
# =====================================================

def sort_rectangle_points(pts):
    pts = np.array(pts)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.int32)


def compute_homography(aruco_centers, world_map):
    img_pts, world_pts = [], []
    for mid, (X_cm, Z_cm) in world_map.items():
        if mid not in aruco_centers:
            return None
        cx, cy = aruco_centers[mid]
        img_pts.append([cx, cy])
        world_pts.append([X_cm, Z_cm])
    return cv2.findHomography(np.array(img_pts), np.array(world_pts))[0]


def pixel_to_world(H, x_px, y_px):
    pt = np.array([[[x_px, y_px]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)[0][0]
    return float(out[0]), float(out[1])

# =====================================================
# ============== MOTION PRIMITIVES ====================
# =====================================================

class PickAndPlaceRobot(RobotArm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Initialize internal state to match HOME to prevent jumps
        self.cur_b = HOME_BASE
        self.cur_s = HOME_SHOULDER
        self.cur_e = HOME_ELBOW
        self.home()

    def home(self):
        print("[ROBOT] → Moving to HOME position")
        self.move_to_angles(HOME_BASE, HOME_SHOULDER, HOME_ELBOW, GRIP_OPEN, steps=STEPS_SMOOTH*2)

    def move_to_angles(self, b, s, e, g, steps=STEPS_SMOOTH):
        """ Smoothly move to specific angles using interpolation """
        if steps <= 1:
            self.send_cmd(b, s, e, g)
            self.cur_b, self.cur_s, self.cur_e = b, s, e
            return

        diff_b = (b - self.cur_b) / steps
        diff_s = (s - self.cur_s) / steps
        diff_e = (e - self.cur_e) / steps

        for i in range(1, steps + 1):
            self.send_cmd(
                self.cur_b + diff_b * i,
                self.cur_s + diff_s * i,
                self.cur_e + diff_e * i,
                g
            )
            time.sleep(0.02)
        
        self.cur_b, self.cur_s, self.cur_e = b, s, e

    def orient_base_to(self, x_robot, y_robot):
        """ Only rotate base to face the target """
        if abs(y_robot) < 0.1:
            y_robot = 0.001 * (1 if y_robot >= 0 else -1)
        angle_rad = math.atan2(x_robot, y_robot)
        base_deg = 90 - math.degrees(angle_rad)
        print(f"[ROBOT] Orient base → {base_deg:.1f}°")
        self.send_cmd(base_deg, self.cur_s, self.cur_e, GRIP_OPEN)
        time.sleep(0.8)

    def approach_and_pick(self, x, y, z_table):
        """ Executing pick sequence using coordinates and defined constants """
        print(f"[ROBOT] Bắt đầu gắp tại X={x:.1f} Z={y:.1f}")

        # BƯỚC 1: Di chuyển đến vị trí chờ (HOVER)
        self.move_to(x, y, HOVER_HEIGHT, g=GRIP_OPEN, steps=STEPS_SMOOTH) 
        time.sleep(0.5)

        # BƯỚC 2: Hạ xuống vị trí tiếp cận (PRE_GRAB)
        self.move_to(x, y, PRE_GRAB_HEIGHT, g=GRIP_OPEN, steps=STEPS_SMOOTH)
        time.sleep(0.3)

        # BƯỚC 3: Hạ xuống vị trí gắp (GRAB)
        self.move_to(x, y, GRAB_HEIGHT, g=GRIP_OPEN, steps=STEPS_SMOOTH//2)
        time.sleep(0.3)

        # BƯỚC 4: Đóng kẹp
        self.send_cmd(self.cur_b, self.cur_s, self.cur_e, GRIP_CLOSE)
        time.sleep(0.8)

        # BƯỚC 5: Nhấc lên (LIFT)
        self.move_to(x, y, LIFT_HEIGHT, g=GRIP_CLOSE, steps=STEPS_SMOOTH)
        time.sleep(0.5)

    def place_at(self, x, y):
        """ Executing place sequence """
        print(f"[ROBOT] Placing back at X={x:.1f} Y={y:.1f}")

        # Go above place position
        self.move_to(x, y, HOVER_HEIGHT, g=GRIP_CLOSE, steps=STEPS_SMOOTH)

        # Go down
        self.move_to(x, y, PRE_GRAB_HEIGHT, g=GRIP_CLOSE, steps=STEPS_SMOOTH)

        # Release
        self.move_to(x, y, GRAB_HEIGHT, g=GRIP_OPEN, steps=STEPS_SMOOTH//2)
        time.sleep(0.6)

        # Lift back up
        self.move_to(x, y, HOVER_HEIGHT, g=GRIP_OPEN, steps=STEPS_SMOOTH)
        print("[ROBOT] Object placed")

# =====================================================
# ===================== MAIN ==========================
# =====================================================

def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        raise RuntimeError("❌ Cannot open camera")
    # ArUco
    aruco_dict = cv2.aruco.getPredefinedDictionary(DICT_TYPE)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    # YOLO
    print("[INFO] Loading YOLO...")
    model = YOLO(MODEL_PATH)
    model.to(DEVICE)
    print(f"[INFO] YOLO on {DEVICE}")

    # Robot (our extended version)
    print("[INFO] Connecting robot...")
    robot = PickAndPlaceRobot()           # ← changed here
    print("[INFO] Robot ready")

    H = None
    stable_count = 0
    last_pos = None
    has_picked = False
    target_place_x, target_place_y = 15.0, 10.0   # ← can also use first detection pos

    print("[INFO] Press 'q' to quit | 'r' to reset state")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        overlay = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. ArUco + Homography
        corners, ids, _ = detector.detectMarkers(gray)
        aruco_centers = {}

        if ids is not None:
            for i, mid in enumerate(ids.flatten()):
                pts = corners[i][0]
                cx = int(pts[:,0].mean())
                cy = int(pts[:,1].mean())
                aruco_centers[mid] = (cx, cy)

        if all(mid in aruco_centers for mid in ARUCO_WORLD_CM):
            rect_pts = sort_rectangle_points([aruco_centers[mid] for mid in ARUCO_WORLD_CM])
            cv2.fillPoly(overlay, [rect_pts], (0,255,0))
            cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
            cv2.polylines(frame, [rect_pts], True, (0,200,0), 2)

            H_new = compute_homography(aruco_centers, ARUCO_WORLD_CM)
            if H_new is not None:
                H = H_new

        # 2. Detection & pick logic
        if H is not None and not has_picked:
            mask = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillPoly(mask, [rect_pts], 255)
            masked = cv2.bitwise_and(frame, frame, mask=mask)

            results = model(masked, conf=CONF_THRES, device=DEVICE, verbose=False)

            for r in results:
                for box in r.boxes:
                    x1,y1,x2,y2 = map(int, box.xyxy[0])
                    conf = float(box.conf)

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    Xw, Zw = pixel_to_world(H, cx, cy)
                    Xr = Xw
                    Zr = Zw - Z_OFFSET - BOX_DEPTH / 2   # center of object

                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
                    cv2.circle(frame, (cx,cy), 4, (255,0,0), -1)
                    cv2.putText(frame, f"X={Xr:.1f} Zr={Zr:.1f}", (x1, y2+18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

                    if conf >= CONF_TRIGGER:
                        if last_pos is None or abs(Xr - last_pos[0]) < 0.6 and abs(Zr - last_pos[1]) < 0.6:
                            stable_count += 1
                        else:
                            stable_count = 1
                            last_pos = (Xr, Zr)

                        cv2.putText(frame, f"Stable {stable_count}/{STABLE_FRAMES}",
                                    (x1, y1-12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)

                        if stable_count >= STABLE_FRAMES:
                            print("\n" + "="*60)
                            print(" OBJECT STABLE → STARTING PICK & PLACE")
                            print("="*60)

                            # ── Real pick & place sequence ──
                            robot.orient_base_to(Xr, Zr)
                            robot.approach_and_pick(Xr, Zr, z_table=Zr + BOX_DEPTH/2)
                            robot.home()                         # or go to safe place
                            robot.place_at(target_place_x, target_place_y)
                            robot.home()

                            has_picked = True
                            print("Sequence finished. Object should be placed.\n")

        cv2.imshow("Vision Pipeline", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            has_picked = False
            stable_count = 0
            last_pos = None
            print("[Reset] Ready for next object")
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    robot.close()
    print("[INFO] Finished.")

if __name__ == "__main__":
    main()