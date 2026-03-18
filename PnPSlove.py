import math
from Vision.Slove import *
from Pnp_const import  *

###############################################
#三向旋转角点
def rotate_by_z(x, y, theta_z):
    rotation_matrix = np.array([
        [np.cos(theta_z),-np.sin(theta_z)],
        [np.sin(theta_z),np.cos(theta_z)]
    ])
    point = np.array([x,y])

    return np.dot(rotation_matrix,point)

def rotate_by_x(y, z, theta_x):
    rotation_matrix = np.array([
        [np.cos(theta_x), -np.sin(theta_x)],
        [np.sin(theta_x), np.cos(theta_x)]
    ])
    point= np.array([y,z])
    return np.dot(rotation_matrix,point)

def rotate_by_y(z, x, theta_y):
    rotation_matrix = np.array([
        [np.cos(theta_y), -np.sin(theta_y)],
        [np.sin(theta_y), np.cos(theta_y)]
    ])
    point = np.array([z, x])
    return np.dot(rotation_matrix, point)
###############################################

def get_camera_matrix(frame,box_cnt):

    # points_2D = box_cnt
    points_2D = np.array(box_cnt, dtype="double")
    ret, rvec, tvec = cv2.solvePnP(points_3D, points_2D, camera_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    return ret , rvec, tvec

#通过旋转向量计算欧拉角
def get_euler_angle_matrix(rotation_vector):
    # 旋转向量 -- 旋转矩阵
    R, _ = cv2.Rodrigues(rotation_vector)

    # pitch
    pitch = math.atan2(R[2, 1], R[2, 2])

    #yaw roll
    #######################################
    # # 计算偏航角（绕 Y 轴）
    # yaw = math.atan2(-R[2, 0], math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    #
    # # 计算滚转角（绕 Z 轴）
    # roll = math.atan2(R[1, 0], R[0, 0])
    #######################################
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy < 1e-6:
        yaw = 0  # 万向锁，强制偏航角为 0
        roll = math.atan2(-R[1, 2], R[1, 1])
    else:
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw










def main():
    # 绕 X 轴旋转 30 度的旋转向量
    theta = np.radians(30)
    axis = np.array([1, 0, 0])  # X 轴
    rotation_vector = theta * axis.reshape(3, 1)

    # 调用函数
    nroll, npitch, nyaw = get_euler_angle_matrix(rotation_vector)


    # 输出结果
    print(f"now Roll: {math.degrees(nroll):.6f}°")
    print(f"now Pitch: {math.degrees(npitch):.6f}°")
    print(f"now Yaw: {math.degrees(nyaw):.6f}°")




if __name__ == '__main__':
    main()