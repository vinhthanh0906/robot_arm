import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
import numpy as np

# ================= CẤU HÌNH ROBOT (MASTER) =================
# Kích thước (cm) - ĐÃ ĐỒNG BỘ
L1 = 10.5   # Đã cập nhật theo simulator
L2 = 12.5  # Đã cập nhật theo simulator
BASE_HEIGHT = 8.8 

# Tọa độ Robot (cm)
ROBOT_X = 11.4
ROBOT_Z = 27.0

# --- CẤU HÌNH GIỚI HẠN GÓC ---
vec_x_right = 14 - ROBOT_X  
vec_z_right = 0 - ROBOT_Z   
ANGLE_LIMIT_RIGHT_RAD = math.atan2(vec_x_right, -vec_z_right) 
ANGLE_LIMIT_RIGHT_DEG = math.degrees(ANGLE_LIMIT_RIGHT_RAD)   
ANGLE_LIMIT_LEFT_DEG = ANGLE_LIMIT_RIGHT_DEG + 100.0

LIMIT_SHOULDER_MAX = 90
LIMIT_ELBOW_MAX = 90

def calculate_ik_strict(x_target, z_target):
    dx = x_target - ROBOT_X
    dz = z_target - ROBOT_Z
    current_angle_deg = math.degrees(math.atan2(dx, -dz))
    delta_angle = current_angle_deg - ANGLE_LIMIT_RIGHT_DEG
    
    if delta_angle > 0.5: 
        return False, f"LOI Base: Qua Phai ({current_angle_deg:.1f})", None
    if delta_angle < -100.0:
        return False, f"LOI Base: Qua Trai ({current_angle_deg:.1f})", None

    servo_base = abs(delta_angle)

    d_horizontal = math.sqrt(dx**2 + dz**2)
    dy = (3.0/2) - BASE_HEIGHT 
    d_reach = math.sqrt(d_horizontal**2 + dy**2)
    
    if d_reach > (L1 + L2):
        return False, f"LOI: Xa qua ({d_reach:.1f}cm)", None
    
    try:
        cos_alpha = (L1**2 + d_reach**2 - L2**2) / (2 * L1 * d_reach)
        alpha = math.acos(max(-1, min(1, cos_alpha)))
        beta = math.atan2(dy, d_horizontal)
        
        theta1_rad = beta + alpha
        theta1_deg = math.degrees(theta1_rad) 
        
        if theta1_deg < 0 or theta1_deg > LIMIT_SHOULDER_MAX:
             return False, f"LOI Vai: {theta1_deg:.0f}", None

        cos_gamma = (L1**2 + L2**2 - d_reach**2) / (2 * L1 * L2)
        gamma = math.acos(max(-1, min(1, cos_gamma)))
        theta2_deg = math.degrees(gamma) 
        
        # Mapping Servo
        servo_shoulder = theta1_deg * (60 / 90)
        bend_angle = 180 - theta2_deg
        servo_elbow = 60 - (bend_angle * (60 / 90)) # Logic mới: Thẳng=60, Vuông=0
        servo_elbow = max(0, min(60, servo_elbow))

        arduino_msg = f"B:{int(servo_base)},S:{int(servo_shoulder)},E:{int(servo_elbow)}"

        j1_r = L1 * math.cos(theta1_rad)
        j1_h = BASE_HEIGHT + L1 * math.sin(theta1_rad)
        angle_l2 = theta1_rad - (math.pi - gamma)
        j2_r = j1_r + L2 * math.cos(angle_l2)
        j2_h = j1_h + L2 * math.sin(angle_l2)
        
        joint_coords = [(0, BASE_HEIGHT), (j1_r, j1_h), (j2_r, j2_h)]
    
        # Trả về theo đúng thứ tự
        return True, "HOP LE", joint_coords, d_horizontal, theta1_deg, theta2_deg, arduino_msg  
        
    except Exception as e:
        return False, "Loi Toan Hoc", None

def visualize_once(x_in, z_in):
    # [QUAN TRỌNG] Đóng các cửa sổ cũ để tránh treo máy
    plt.close('all')
    
    is_valid, msg, data = calculate_ik_strict(x_in, z_in)
    
    fig = plt.figure(figsize=(10, 5))
    fig.canvas.manager.set_window_title(f"Sim: X={x_in:.1f} Z={z_in:.1f}")

    # 1. TOP VIEW
    ax1 = fig.add_subplot(121)
    color = 'blue' if is_valid else 'red'
    ax1.set_title(f"Trang thai: {msg}", color=color, fontweight='bold')
    
    ax1.add_patch(patches.Rectangle((0,0), 23.7, 17, fill=False, ec='black'))
    ax1.plot(ROBOT_X, ROBOT_Z, 'mo', ms=8)
    ax1.add_patch(patches.Rectangle((x_in - 1.5, z_in - 1.5), 3, 3, color=color, alpha=0.5))
    ax1.plot([ROBOT_X, x_in], [ROBOT_Z, z_in], '--', color=color)
    
    # Safe Cone
    len_cone = 30
    xr = ROBOT_X + len_cone * math.sin(ANGLE_LIMIT_RIGHT_RAD)
    zr = ROBOT_Z - len_cone * math.cos(ANGLE_LIMIT_RIGHT_RAD)
    ax1.plot([ROBOT_X, xr], [ROBOT_Z, zr], 'g-', alpha=0.3)
    ang_left = math.radians(ANGLE_LIMIT_RIGHT_DEG - 100)
    xl = ROBOT_X + len_cone * math.sin(ang_left)
    zl = ROBOT_Z - len_cone * math.cos(ang_left)
    ax1.plot([ROBOT_X, xl], [ROBOT_Z, zl], 'g-', alpha=0.3)

    ax1.set_xlim(-5, 30); ax1.set_ylim(-5, 35)
    ax1.invert_yaxis(); ax1.grid(True); ax1.set_aspect('equal')

    # 2. SIDE VIEW
    ax2 = fig.add_subplot(122)
    ax2.axhline(0, color='brown', lw=3)
    
    if is_valid and data:
        js = data[2] # joints
        ax2.plot([p[0] for p in js], [p[1] for p in js], 'o-', lw=4, color='blue')
        ax2.add_patch(patches.Rectangle((data[3]-1.5, 0), 3, 3, color='green', alpha=0.5))
        
        info = (f"Dist: {data[3]:.1f}cm\n"
                f"Vai: {data[4]:.1f}\n"
                f"Khuyu: {data[5]:.1f}\n"
                f"CMD: {data[6]}")
        ax2.text(0, 20, info, color='blue', fontsize=10, bbox=dict(fc='white', ec='blue'))
        print(f">>> SIMULATOR: {data[6]}")
    else:
        ax2.text(15, 15, "INVALID", color='red', ha='center')

    ax2.set_xlim(-5, 30); ax2.set_ylim(0, 30)
    ax2.grid(True); ax2.set_aspect('equal')
    plt.show()

if __name__ == "__main__":
    while True:
        try:
            inp = input("X Z: ")
            if inp == 'q': break
            p = inp.split()
            visualize_once(float(p[0]), float(p[1]))
        except: pass