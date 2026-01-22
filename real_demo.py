import cv2
import numpy as np
import torch
from ultralytics import YOLO
import time
import math

# ================= ROBOT CONTROLLER =================
from robot_new_2 import RobotArm
# [MỚI] Import trình mô phỏng
from similator import visualize_once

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

# ----- Robot Parameters -----
BOX_DEPTH         = 6.0
HOVER_HEIGHT      = 12.0       
PRE_GRAB_HEIGHT   = 6.5        
GRAB_HEIGHT       = 2.0        # Hạ sát xuống
LIFT_HEIGHT       = 10.0       

HOME_BASE     = 10
HOME_SHOULDER = 60
HOME_ELBOW    = 106

GRIP_OPEN    = 35
GRIP_CLOSE   = 80              
STEPS_SMOOTH = 12              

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
        if mid not in aruco_centers: return None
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
        self.cur_b = HOME_BASE
        self.cur_s = HOME_SHOULDER
        self.cur_e = HOME_ELBOW
        self.home()

    def home(self):
        self.move_to_angles(HOME_BASE, HOME_SHOULDER, HOME_ELBOW, GRIP_CLOSE, steps=STEPS_SMOOTH*2)

    def move_to_angles(self, b, s, e, g, steps=STEPS_SMOOTH):
        if steps <= 1:
            self.send_cmd(b, s, e, g)
            self.cur_b, self.cur_s, self.cur_e = b, s, e
            return
        diff_b = (b - self.cur_b) / steps
        diff_s = (s - self.cur_s) / steps
        diff_e = (e - self.cur_e) / steps
        for i in range(1, steps + 1):
            self.send_cmd(self.cur_b + diff_b * i, self.cur_s + diff_s * i, self.cur_e + diff_e * i, g)
            time.sleep(0.02)
        self.cur_b, self.cur_s, self.cur_e = b, s, e

    def orient_base_to(self, x_robot, y_robot):
        pass 

    def approach_and_pick(self, x, y, z_table):
        print(f"[PICK] Gắp tại X={x:.1f} Z={y:.1f}")
        # B1: Hover
        self.move_to(x, y, HOVER_HEIGHT, g=GRIP_OPEN, steps=STEPS_SMOOTH * 2) 
        time.sleep(0.3)
        # B2: Pre-grab
        self.move_to(x, y, PRE_GRAB_HEIGHT, g=GRIP_OPEN, steps=STEPS_SMOOTH)
        time.sleep(0.2)
        # B3: Grab
        self.move_to(x, y, GRAB_HEIGHT, g=GRIP_OPEN, steps=STEPS_SMOOTH)
        time.sleep(0.3)
        # B4: Close
        self.send_cmd(self.cur_b, self.cur_s, self.cur_e, GRIP_CLOSE)
        time.sleep(0.6)
        # B5: Lift
        self.move_to(x, y, LIFT_HEIGHT, g=GRIP_CLOSE, steps=STEPS_SMOOTH)
        time.sleep(0.3)

    def place_at(self, x, y):
        print(f"[PLACE] Trả về X={x:.1f} Y={y:.1f}")
        
        # 1. Di chuyển đến phía trên
        self.move_to(x, y, HOVER_HEIGHT, g=GRIP_CLOSE, steps=STEPS_SMOOTH)
        
        # 2. Hạ thấp xuống (vẫn đóng kẹp)
        self.move_to(x, y, PRE_GRAB_HEIGHT, g=GRIP_CLOSE, steps=STEPS_SMOOTH)
        
        # 3. Hạ xuống sát mặt bàn (vẫn đóng kẹp) - ĐÃ HẠ THẤP
        self.move_to(x, y, GRAB_HEIGHT, g=GRIP_CLOSE, steps=STEPS_SMOOTH)
        
        print(">>> ĐANG GIỮ VẬT... (2s)")
        time.sleep(2.0)

        # 4. Mở kẹp (Thả vật)
        self.send_cmd(self.cur_b, self.cur_s, self.cur_e, GRIP_OPEN)
        time.sleep(0.5) 

        # 5. Nhấc lên
        self.move_to(x, y, HOVER_HEIGHT, g=GRIP_OPEN, steps=STEPS_SMOOTH)
        print("[DONE] Đã trả vật.")

# =====================================================
# ===================== MAIN ==========================
# =====================================================

def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened(): raise RuntimeError("❌ Cannot open camera")
    
    aruco_dict = cv2.aruco.getPredefinedDictionary(DICT_TYPE)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    print("[INFO] Loading YOLO...")
    model = YOLO(MODEL_PATH)
    model.to(DEVICE)
    print(f"[INFO] YOLO on {DEVICE}")
    print("[INFO] Connecting robot...")
    robot = PickAndPlaceRobot()          
    
    H = None
    stable_count = 0
    last_pos = None
    
    # Biến lưu tọa độ cố định
    locked_coords = None 

    print("[INFO] Press 'q' to quit | 'r' to UNLOCK coords and search again")

    while True:
        # Nếu đã có tọa độ khóa, KHÔNG cần đọc camera để xử lý ảnh
        if locked_coords is not None:
            # --- CHẾ ĐỘ VÒNG LẶP VĨNH VIỄN ---
            Xr, Zr = locked_coords
            
            print("\n" + "∞"*30)
            print(f"♻️ LOOP MODE: X={Xr:.1f} Z={Zr:.1f}")
            print("∞"*30)
            
            # 1. Gắp
            robot.approach_and_pick(Xr, Zr, z_table=Zr + BOX_DEPTH/2)
            robot.home()
            
            # 2. Trả về đúng chỗ cũ & Đợi 2s (Logic trong hàm place_at)
            robot.place_at(Xr, Zr)
            robot.home()

            # [MỚI] 3. MỞ BẢNG MÔ PHỎNG (Sẽ dừng robot cho đến khi bạn tắt bảng)
            print(">>> Đang mở bảng mô phỏng... (Tắt bảng để robot chạy tiếp)")
            visualize_once(Xr, Zr)
            
            # Kiểm tra xem người dùng có muốn thoát/reset trong lúc robot chạy không
            # (Lưu ý: Camera sẽ bị đứng hình trong lúc robot chạy vì code này đơn luồng)
            k = cv2.waitKey(100) & 0xFF
            if k == ord('q'): break
            if k == ord('r'): 
                locked_coords = None
                print("[RESET] Đã xóa tọa độ cũ. Quét tìm vật mới...")
                robot.home()
            
            continue # Quay lại đầu vòng lặp while ngay lập tức

        # =================================================================
        # CHỈ CHẠY PHẦN DƯỚI NÀY KHI CHƯA CÓ TỌA ĐỘ (Cần tìm vật)
        # =================================================================
        ret, frame = cap.read()
        if not ret: break

        overlay = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        aruco_centers = {}
        if ids is not None:
            for i, mid in enumerate(ids.flatten()):
                pts = corners[i][0]
                cx, cy = int(pts[:,0].mean()), int(pts[:,1].mean())
                aruco_centers[mid] = (cx, cy)

        if all(mid in aruco_centers for mid in ARUCO_WORLD_CM):
            rect_pts = sort_rectangle_points([aruco_centers[mid] for mid in ARUCO_WORLD_CM])
            cv2.polylines(frame, [rect_pts], True, (0,200,0), 2)
            H_new = compute_homography(aruco_centers, ARUCO_WORLD_CM)
            if H_new is not None: H = H_new

        if H is not None:
            mask = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillPoly(mask, [rect_pts], 255)
            masked = cv2.bitwise_and(frame, frame, mask=mask)
            results = model(masked, conf=CONF_THRES, device=DEVICE, verbose=False)

            for r in results:
                for box in r.boxes:
                    x1,y1,x2,y2 = map(int, box.xyxy[0])
                    conf = float(box.conf)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    Xw, Zw = pixel_to_world(H, cx, cy)
                    Xr = Xw 
                    Zr = Zw - BOX_DEPTH / 2 + 1.2

                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
                    cv2.putText(frame, f"X={Xr:.1f} Z={Zr:.1f}", (x1, y2+20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

                    if conf >= CONF_TRIGGER:
                        if last_pos and abs(Xr - last_pos[0]) < 0.6 and abs(Zr - last_pos[1]) < 0.6:
                            stable_count += 1
                        else:
                            stable_count = 1
                            last_pos = (Xr, Zr)

                        cv2.putText(frame, f"Stable {stable_count}/{STABLE_FRAMES}",
                                    (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

                        if stable_count >= STABLE_FRAMES:
                            # --- CHỐT TỌA ĐỘ VÀO BIẾN KHÓA ---
                            locked_coords = (Xr, Zr)
                            
                            # Chụp ảnh 1 lần duy nhất
                            try:
                                cv2.imwrite(f"snapshot_{time.strftime('%H%M%S')}.jpg", frame)
                            except: pass

                            print("\n" + "="*60)
                            print(f"✅ ĐÃ KHÓA TỌA ĐỘ: X={Xr:.1f} Z={Zr:.1f}")
                            print("➡️ CHUYỂN SANG CHẾ ĐỘ VÒNG LẶP (LOOP MODE)")
                            print("="*60)
                            
                            # Không set has_picked = True nữa, mà dùng locked_coords để điều hướng

        cv2.imshow("Vision Pipeline", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord('r'): # Reset thủ công nếu muốn
            stable_count = 0
            last_pos = None
            locked_coords = None
            print("[RESET] Manual reset.")

    cap.release()
    cv2.destroyAllWindows()
    robot.close()

if __name__ == "__main__":
    main()