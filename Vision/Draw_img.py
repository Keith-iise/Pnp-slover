import cv2
from Pnp_const import *

def draw_rect_points(frame,box):
    A, B, C, D = box
    for point,text in zip([A,B,C,D],['A','B','C','D']):
        cv2.circle(frame, point, 3, (255, 255, 255), 10)
        cv2.putText(frame, text, point + [15, 15], cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)

    # A,B,C,D = box
    # cv2.circle(frame, A, 3, (255, 255, 255), 10)
    # cv2.circle(frame, B, 3, (255, 255, 255), 10)
    # cv2.circle(frame, C, 3, (255, 255, 255), 10)
    # cv2.circle(frame, D, 3, (255, 255, 255), 10)
    #
    # cv2.putText(frame, "A", A + [15, 15], cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)
    # cv2.putText(frame, "B", B + [15, 15], cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)
    # cv2.putText(frame, "C", C + [15, 15], cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)
    # cv2.putText(frame, "D", D + [15, 15], cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)

def draw_3D(frame , rvec , tvec,length = 25.0):
    (Z_end, jacobian_z) = cv2.projectPoints(np.array([(0.0, 0.0, length)]), rvec, tvec, camera_matrix, dist)
    (X_end, jacobian_x) = cv2.projectPoints(np.array([(length, 0.0, 0.0)]), rvec, tvec, camera_matrix, dist)
    (Y_end, jacobian_y) = cv2.projectPoints(np.array([(0.0, length, 0.0)]), rvec, tvec, camera_matrix, dist)
    (O, jacobian_o) = cv2.projectPoints(np.array([(0.0, 0.0, 0.0)]), rvec, tvec, camera_matrix, dist)
    # 坐标取整（像素必须为整数）
    Z_end = (int(Z_end[0][0][0]), int(Z_end[0][0][1]))
    X_end = (int(X_end[0][0][0]), int(X_end[0][0][1]))
    Y_end = (int(Y_end[0][0][0]), int(Y_end[0][0][1]))
    O_ = (int(O[0][0][0]), int(O[0][0][1]))

    # 绘制坐标轴（线段从原点 O_ 到各轴端点）
    cv2.line(frame, O_, X_end, (50, 255, 50), 10)  # X 轴（绿色）
    cv2.line(frame, O_, Y_end, (50, 50, 255), 10)  # Y 轴（红色）
    cv2.line(frame, O_, Z_end, (255, 50, 50), 10)  # Z 轴（蓝色）


    # 标注坐标轴标签
    cv2.putText(frame, "X", X_end, cv2.FONT_HERSHEY_SIMPLEX, 3, (5, 150, 5), 10)
    cv2.putText(frame, "Y", Y_end, cv2.FONT_HERSHEY_SIMPLEX, 3, (5, 5, 150), 10)
    cv2.putText(frame, "Z", Z_end, cv2.FONT_HERSHEY_SIMPLEX, 3, (150, 5, 5), 10)

    xt, yt, zt = tvec.flatten()
    xr, yr, zr = rvec.flatten()
    distance = np.linalg.norm(tvec)
    # print(f"xt:{xt}")
    tvec_str = f"Translation [mm]: ({xt:.1f}, {yt:.1f}, {zt:.1f})"
    rvec_str = f"Rotation [rad]: ({xr:.2f}, {yr:.2f}, {zr:.2f})"
    dist_str = f"distance[mm]:({distance:.2f})"

    cv2.putText(frame, tvec_str, (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, rvec_str, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, dist_str, (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)