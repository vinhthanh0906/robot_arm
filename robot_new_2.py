import serial
import time
import math

# =============================================================================
# 1. CẤU HÌNH KÍCH THƯỚC ROBOT
# =============================================================================
L1 = 10.5 
L2_TOTAL = 12.5   # <--- ĐÃ ĐỒNG BỘ VỚI FILE SIMULATOR (Cũ là 15.5)
BASE_HEIGHT_FROM_TABLE = 8.8

# =============================================================================
# 2. TINH CHỈNH CALIBRATION (OFFSET)
# =============================================================================
OFFSET_BASE     =-2.0   
OFFSET_SHOULDER = -9.0   
OFFSET_ELBOW    = -98.0   

# Hệ số nhạy & Tâm
BASE_SENSITIVITY = 1.1   
BASE_CENTER_X    = 15.0

class RobotArm:
    def __init__(self, port="COM9", baudrate=9600):
        self.ser = None
        self.cur_b, self.cur_s, self.cur_e = 0, 60, 106 
        try:
            self.ser = serial.Serial(port, baudrate, timeout=1)
            time.sleep(2) 
            print(f"[ROBOT] ✅ Connected to {port}")
        except Exception as e:
            print(f"[ROBOT] ⚠️ Error: {e} | Simulation Mode")

    def send_cmd(self, b, s, e, g):
        # Cộng thêm 5.0 vào Base như logic cũ của bạn
        b_cmd = max(0, min(180, int(b + OFFSET_BASE + 5.0)))
        s_cmd = max(0, min(180, int(s + OFFSET_SHOULDER)))
        e_cmd = max(0, min(180, int(e + OFFSET_ELBOW)))
        g_cmd = max(10, min(100, int(g)))
        
        cmd = f"B:{b_cmd},S:{s_cmd},E:{e_cmd},G:{g_cmd}\n"
        if self.ser:
            self.ser.write(cmd.encode())
            time.sleep(0.02)
        else:
            # print(f"[SIM] {cmd.strip()}")
            pass

    def move_to(self, x, y, z_table, g=30, steps=10):
        angles = self.calculate_angles(x, y, z_table)
        if angles:
            tgt_b, tgt_s, tgt_e = angles
            if steps <= 1:
                self.send_cmd(tgt_b, tgt_s, tgt_e, g)
            else:
                diff_b = (tgt_b - self.cur_b) / steps
                diff_s = (tgt_s - self.cur_s) / steps
                diff_e = (tgt_e - self.cur_e) / steps
                for i in range(1, steps + 1):
                    self.send_cmd(self.cur_b + diff_b*i, self.cur_s + diff_s*i, self.cur_e + diff_e*i, g)
                    time.sleep(0.03)
            self.cur_b, self.cur_s, self.cur_e = tgt_b, tgt_s, tgt_e
            return True
        return False

    def calculate_angles(self, x_cam, z_cam, y_target):
        # Thông số Z_OFFSET_REAL bạn đang dùng
        Z_OFFSET_REAL = 10.8  
        
        dx = BASE_CENTER_X - x_cam  
        
        # Công thức đảo ngược Z
        reach_R = Z_OFFSET_REAL + (20.0 - z_cam)
        
        height_H = y_target - BASE_HEIGHT_FROM_TABLE 

        D = math.sqrt(reach_R**2 + height_H**2)
        
        if D > (L1 + L2_TOTAL):
            print(f"❌ NGOÀI TẦM VỚI: Cần {D:.2f}cm")
            return None

        alpha1 = math.atan2(height_H, reach_R)
        cos_alpha2 = (L1**2 + D**2 - L2_TOTAL**2) / (2 * L1 * D)
        alpha2 = math.acos(max(-1.0, min(1.0, cos_alpha2)))
        theta_shoulder = math.degrees(alpha1 + alpha2)
        
        cos_beta = (L1**2 + L2_TOTAL**2 - D**2) / (2 * L1 * L2_TOTAL)
        beta = math.degrees(math.acos(max(-1.0, min(1.0, cos_beta))))
        
        raw_theta_base = math.degrees(math.atan2(dx, reach_R))
        theta_base = raw_theta_base * BASE_SENSITIVITY

        return theta_base, theta_shoulder, beta

    def close(self):
        if self.ser: self.ser.close()