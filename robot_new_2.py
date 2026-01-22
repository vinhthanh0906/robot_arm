import serial
import time
import math

# =============================================================================
# 1. CẤU HÌNH MASTER (ĐỒNG BỘ TUYỆT ĐỐI VỚI SIMULATOR)
# =============================================================================
L1 = 10.5           # Chiều dài bắp tay (cm)
L2_TOTAL = 12.5    # Chiều dài cẳng tay (cm)
BASE_HEIGHT = 8.8  # Độ cao vai (cm)

# Tọa độ gốc Robot trong không gian ArUco
ROBOT_X = 11.4
ROBOT_Z = 27.0

# Cấu hình giới hạn góc Base (Servo 0 độ ở bên phải)
vec_x_right = 14 - ROBOT_X
vec_z_right = 0 - ROBOT_Z
ANGLE_LIMIT_RIGHT_RAD = math.atan2(vec_x_right, -vec_z_right)
ANGLE_LIMIT_RIGHT_DEG = math.degrees(ANGLE_LIMIT_RIGHT_RAD)

class RobotArm:
    def __init__(self, port="COM9", baudrate=9600):
        self.ser = None
        # Vị trí khởi tạo (Góc Servo)
        self.cur_b, self.cur_s, self.cur_e = 0, 40, 60 
        try:
            self.ser = serial.Serial(port, baudrate, timeout=1)
            time.sleep(2) 
            print(f"[ROBOT] ✅ Đã kết nối {port}")
        except Exception:
            print(f"[ROBOT] ⚠️ Chế độ mô phỏng (Không có Serial)")

    def send_cmd(self, b_srv, s_srv, e_srv, g):
        """
        Gửi lệnh trực tiếp dựa trên giá trị Servo đã tính toán.
        Hàm này không còn cộng Offset vì việc mapping đã làm ở bước trước.
        """
        b_cmd = max(0, min(100, int(b_srv)))
        s_cmd = max(0, min(60, int(s_srv)))
        e_cmd = max(0, min(60, int(e_srv)))
        g_cmd = max(10, min(100, int(g)))
        
        cmd = f"B:{b_cmd},S:{s_cmd},E:{e_cmd},G:{g_cmd}\n"
        if self.ser:
            self.ser.write(cmd.encode())
            time.sleep(0.02)
        else:
            print(f"[DEBUG CMD] {cmd.strip()}")

    def move_to(self, x_cam, z_cam, y_target, g=30, steps=10):
        # Tính toán giá trị Servo
        res = self.calculate_angles(x_cam, z_cam, y_target)
        if res:
            tgt_b, tgt_s, tgt_e = res
            if steps <= 1:
                self.send_cmd(tgt_b, tgt_s, tgt_e, g)
            else:
                # Nội suy mượt mà
                diff_b = (tgt_b - self.cur_b) / steps
                diff_s = (tgt_s - self.cur_s) / steps
                diff_e = (tgt_e - self.cur_e) / steps
                for i in range(1, steps + 1):
                    self.send_cmd(self.cur_b + diff_b*i, self.cur_s + diff_s*i, self.cur_e + diff_e*i, g)
                    time.sleep(0.03)
            
            self.cur_b, self.cur_s, self.cur_e = tgt_b, tgt_s, tgt_e
            return True
        return False

    def calculate_angles(self, x_target, z_target, y_target):
        """
        Hàm tính toán đồng bộ 100% với logic calculate_ik_strict của simulator.
        Đầu vào x_target, z_target là tọa độ cm từ AI model.
        """
        # 1. Tính toán Base
        dx = x_target - ROBOT_X
        dz = z_target - ROBOT_Z
        current_angle_deg = math.degrees(math.atan2(dx, -dz))
        delta_angle = current_angle_deg - ANGLE_LIMIT_RIGHT_DEG
        
        # Kiểm tra giới hạn Base
        if delta_angle > 0.5 or delta_angle < -100.0:
            print(f"❌ Ngoài tầm quét Base: {current_angle_deg:.1f}°")
            return None
        
        servo_base = abs(delta_angle)

        # 2. Tính toán Khoảng cách
        d_horizontal = math.sqrt(dx**2 + dz**2)
        dy = y_target - BASE_HEIGHT 
        d_reach = math.sqrt(d_horizontal**2 + dy**2)
        
        if d_reach > (L1 + L2_TOTAL):
            print(f"❌ Ngoài tầm với: {d_reach:.1f}cm")
            return None
        
        try:
            # Định lý Cosin
            cos_alpha = (L1**2 + d_reach**2 - L2_TOTAL**2) / (2 * L1 * d_reach)
            alpha = math.acos(max(-1, min(1, cos_alpha)))
            beta_slope = math.atan2(dy, d_horizontal)
            
            theta1_deg = math.degrees(beta_slope + alpha) # Góc Vai hình học
            
            cos_gamma = (L1**2 + L2_TOTAL**2 - d_reach**2) / (2 * L1 * L2_TOTAL)
            gamma_deg = math.degrees(math.acos(max(-1, min(1, cos_gamma))))
            
            # 3. Mapping sang giá trị Servo (0-60)
            # Vai: 0-90 độ thực tế -> 0-60 servo
            servo_shoulder = theta1_deg * (60 / 90)
            
            # Khuỷu: Thẳng (bend=0) -> 60, Vuông (bend=90) -> 0
            bend_angle = 180 - gamma_deg
            servo_elbow = 60 - (bend_angle * (60 / 90))
            
            # Giới hạn an toàn
            servo_shoulder = max(0, min(60, servo_shoulder))
            servo_elbow = max(0, min(60, servo_elbow))

            return servo_base, servo_shoulder, servo_elbow
            
        except Exception:
            return None

    def close(self):
        if self.ser: self.ser.close()