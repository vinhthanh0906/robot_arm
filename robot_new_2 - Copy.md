import serial
import time
import math

### =============================================================================
### 1. CẤU HÌNH KÍCH THƯỚC ROBOT
### =============================================================================
### [SỬA 1]: Đo đoạn bắp tay (cm)
L1 = 10.5 

### [SỬA 2]: Đo đoạn cẳng tay + kẹp (cm) [QUAN TRỌNG]
L2_TOTAL = 13.5  # Đã sửa từ 22.0 thành 13.5 theo thực tế

### [SỬA 3]: Chiều cao vai
BASE_HEIGHT_FROM_TABLE = 8.5 


### =============================================================================
### 2. TINH CHỈNH CALIBRATION (OFFSET)
### =============================================================================
### Công thức: Servo_Output = Math_Angle + OFFSET
### Math_Angle tại (15,10) là: Vai ~11.2 độ, Khuỷu ~45.1 độ

OFFSET_BASE     = -5.0   # Giữ nguyên nếu hướng thẳng ok
OFFSET_SHOULDER = -11.2  # Sửa từ -60.4 thành -11.2
OFFSET_ELBOW    = -4.1   # Sửa từ -3.7 thành -4.1

class RobotArm:
    def __init__(self, port="COM9", baudrate=9600):
        self.ser = None
        # Lưu vị trí hiện tại của các khớp để tính toán đường đi mượt
        self.cur_b = 90
        self.cur_s = 90
        self.cur_e = 90
        
        try:
            self.ser = serial.Serial(port, baudrate, timeout=1)
            time.sleep(2) 
            print(f"[ROBOT] ✅ Connected to {port}")
        except Exception as e:
            print(f"[ROBOT] ⚠️ Error: {e}")
            print("[ROBOT] 🚀 Simulation Mode")

    def send_cmd(self, b, s, e, g):
        """ Gửi lệnh xuống Arduino """
        # Áp dụng offset và giới hạn góc (0-180)
        b = max(0, min(180, int(b + OFFSET_BASE)))
        s = max(0, min(180, int(s + OFFSET_SHOULDER)))
        e = max(0, min(180, int(e + OFFSET_ELBOW)))
        g = max(10, min(100, int(g)))
        
        cmd = f"B:{b},S:{s},E:{e},G:{g}\n"
        if self.ser:
            self.ser.write(cmd.encode())
            # Nghỉ rất ngắn để tránh nghẽn lệnh ở baudrate 9600
            time.sleep(0.02)
        else:
            print(f"[SIM] {cmd.strip()}")

    def move_to(self, x, y, z_table, g=30, steps=10):
        """ 
        Di chuyển đến tọa độ (x,y) và độ cao z_table (cm) 
        steps: Số bước chia nhỏ để làm mượt chuyển động (Càng lớn càng chậm & mượt)
        """
        angles = self.calculate_angles(x, y, z_table)
        if angles:
            tgt_b, tgt_s, tgt_e = angles
            
            # Nếu steps <= 1 thì chạy ngay lập tức (Logic cũ)
            if steps <= 1:
                self.send_cmd(tgt_b, tgt_s, tgt_e, g)
                self.cur_b, self.cur_s, self.cur_e = tgt_b, tgt_s, tgt_e
                return True

            # --- LOGIC CHIA NHỎ BƯỚC ĐI (SMOOTHING) ---
            diff_b = (tgt_b - self.cur_b) / steps
            diff_s = (tgt_s - self.cur_s) / steps
            diff_e = (tgt_e - self.cur_e) / steps

            for i in range(1, steps + 1):
                temp_b = self.cur_b + diff_b * i
                temp_s = self.cur_s + diff_s * i
                temp_e = self.cur_e + diff_e * i
                
                self.send_cmd(temp_b, temp_s, temp_e, g)
                
                # Thời gian nghỉ giữa các bước nhỏ (Tăng lên nếu muốn chậm hơn nữa)
                time.sleep(0.03) 

            # Cập nhật vị trí hiện tại
            self.cur_b = tgt_b
            self.cur_s = tgt_s
            self.cur_e = tgt_e
            
            # In ra để debug xem nó tính ra góc bao nhiêu
            print(f"[MOVE] TGT: X{x:.1f} Z(Reach){y:.1f} Y(Height){z_table} -> ANG: {tgt_b:.0f},{tgt_s:.0f},{tgt_e:.0f}")
            return True
        return False

    def close(self):
        if self.ser: self.ser.close()

    def calculate_angles(x_cam, z_cam, y_target):
        # 1. Tính toán tọa độ đích thực tế
        # Lấy Z_OFFSET từ file config hoặc truyền vào (giả sử 11.5 như trong real_demo)
        Z_OFFSET_REAL = 11.5  
        
        # Tính Dx, Dy (Reach), Height
        dx = x_cam - 15.0  # Giả sử tâm robot tại 15.0
        reach_R = Z_OFFSET_REAL + z_cam
        height_H = y_target - BASE_HEIGHT_FROM_TABLE # 3.0 - 8.5 = -5.5

        # 2. Tính cạnh huyền D (Khoảng cách từ vai đến điểm gắp)
        D = math.sqrt(reach_R**2 + height_H**2)

        # KIỂM TRA TẦM VỚI (RẤT QUAN TRỌNG VỚI TAY NGẮN)
        if D > (L1 + L2_TOTAL):
            print(f"❌ NGOÀI TẦM VỚI: Cần {D:.2f}cm nhưng tay chỉ dài {L1 + L2_TOTAL}cm")
            return None, None, None

        # 3. Tính các góc tam giác (Luật Cosin)
        
        # Góc nâng của đường D (alpha1)
        alpha1 = math.atan2(height_H, reach_R)
        
        # Góc trong tại Vai (alpha2)
        cos_alpha2 = (L1**2 + D**2 - L2_TOTAL**2) / (2 * L1 * D)
        # Kẹp giá trị trong khoảng [-1, 1] để tránh lỗi math domain
        cos_alpha2 = max(-1.0, min(1.0, cos_alpha2)) 
        alpha2 = math.acos(cos_alpha2)
        
        # Góc trong tại Khuỷu (beta)
        cos_beta = (L1**2 + L2_TOTAL**2 - D**2) / (2 * L1 * L2_TOTAL)
        cos_beta = max(-1.0, min(1.0, cos_beta))
        beta = math.acos(cos_beta)

        # 4. Tính góc Servo (Kết hợp Offset)
        
        # Góc Vai hình học = alpha1 + alpha2
        theta_shoulder = math.degrees(alpha1 + alpha2)
        # Output Vai = Góc hình học + Offset
        servo_shoulder = theta_shoulder + OFFSET_SHOULDER

        # Góc Khuỷu hình học (Góc ngoài = 180 - beta)
        # Với tay ngắn, beta thường rất lớn (~135 độ), nên góc ngoài khoảng 45 độ
        theta_elbow_ext = 180.0 - math.degrees(beta)
        # Output Khuỷu = Góc ngoài + Offset
        servo_elbow = theta_elbow_ext + OFFSET_ELBOW
        
        # Góc Base (Xoay theo dx)
        # Giả sử servo 5 là thẳng, lệch dx -> xoay góc atan2(dx, reach)
        angle_base = math.degrees(math.atan2(dx, reach_R))
        servo_base = 5.0 + angle_base + OFFSET_BASE

        return servo_base, servo_shoulder, servo_elbow