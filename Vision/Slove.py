import cv2
import numpy as np
def sort_points(points):
    """
    将输入的四个点按左上、右上、右下、左下的顺序排序。

    参数:
        points: 一个 (4, 1, 2) 的 NumPy 数组，表示四个点的坐标。

    返回:
        sorted_points: 一个 (4, 2) 的 NumPy 数组，表示排序后的点。
    """
    # 将输入点展平为 (4, 2) 的形式
    points = points.reshape(-1, 2)

    # 计算每个点的 x + y 和 x - y
    sum_coords = points.sum(axis=1)  # x + y
    diff_coords = np.diff(points, axis=1).flatten()  # x - y

    # 根据规则排序
    top_left = points[np.argmin(sum_coords)]  # x + y 最小
    top_right = points[np.argmax(diff_coords)]  # x - y 最大
    bottom_right = points[np.argmax(sum_coords)]  # x + y 最大
    bottom_left = points[np.argmin(diff_coords)]  # x - y 最小

    # 返回排序后的点
    sorted_points = np.array([top_left, top_right, bottom_right, bottom_left])
    return sorted_points



def track_contours(previous_contours, current_contours, weights=(0.5, 0.3, 0.2)):
    """
    轮廓追踪函数
    :param previous_contours: 上一帧的轮廓列表
    :param current_contours: 当前帧的轮廓列表
    :param weights: 匹配权重（距离，面积，形状）默认(0.5, 0.3, 0.2)
    :return: 匹配的当前帧轮廓列表（与previous_contours顺序对应）
    """
    matched_contours = []

    # 遍历每个上一帧的轮廓
    for prev_cnt in previous_contours:
        best_match = None
        min_score = float('inf')

        # 计算上一帧轮廓的特征
        prev_m = cv2.moments(prev_cnt)
        prev_area = prev_m['m00']
        prev_cx = prev_m['m10'] / prev_m['m00'] if prev_m['m00'] != 0 else 0
        prev_cy = prev_m['m01'] / prev_m['m00'] if prev_m['m00'] != 0 else 0

        # 遍历当前帧所有轮廓
        for curr_cnt in current_contours:
            # 计算当前轮廓特征
            curr_m = cv2.moments(curr_cnt)
            curr_area = curr_m['m00']
            curr_cx = curr_m['m10'] / curr_m['m00'] if curr_m['m00'] != 0 else 0
            curr_cy = curr_m['m01'] / curr_m['m00'] if curr_m['m00'] != 0 else 0

            # 计算三个匹配指标
            # 1. 中心点距离（归一化到0-1）
            distance = np.sqrt((curr_cx - prev_cx) ** 2 + (curr_cy - prev_cy) ** 2)

            # 2. 面积相似度（相对差异）
            area_diff = abs(curr_area - prev_area) / (prev_area + 1e-5)  # 防止除零

            # 3. 形状相似度（使用Hu矩）
            shape_diff = cv2.matchShapes(prev_cnt, curr_cnt, cv2.CONTOURS_MATCH_I3, 0)

            # 综合加权得分（权重可自定义调整）
            score = (weights[0] * distance +
                     weights[1] * area_diff +
                     weights[2] * shape_diff)

            # 更新最佳匹配
            if score < min_score:
                min_score = score
                best_match = curr_cnt

        matched_contours.append(best_match)

    return matched_contours


def distance(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

A, B, C, D = 0, 0, 0, 0
last_points = []
first_frame = True
def track_points(cnt):
    global first_frame , last_points,A,B,C,D
    ret = True
    if first_frame:
        A_old, B_old, C_old, D_old = [x[0] for x in cnt]

        # print(A_old, B_old, C_old, D_old)
        last_points = [A, B, C, D] = [A_old, B_old, C_old, D_old]
        first_frame = False
    else:
        for P in cnt:
            error = []
            for P_ in last_points:
                error.append(distance(P[0], P_))
            index = error.index(min(error))
            if index == 0:
                A = P[0]
            elif index == 1:
                B = P[0]
            elif index == 2:
                C = P[0]
            else:
                D = P[0]
            last_points = [A, B, C, D]

    # 计算四个边的长度
    # d1 = distance(A, B)
    # d2 = distance(B, C)
    # d3 = distance(C, D)
    # d4 = distance(D, A)
    # 计算对边长
    diag1 = distance(A, B)
    diag2 = distance(C, D)
    #矩形对边长度相等
    if not (0.9 < diag1 / diag2 < 1.1):
        first_frame = True
        ret = False
    return ret,A,B,C,D