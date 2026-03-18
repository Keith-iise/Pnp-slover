import cv2
import numpy as np


DEBUG = True

def perprocessing(img):
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    _,thresh = cv2.threshold(gray,127,255,cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV)
    thresh = cv2.medianBlur(thresh,5)
    if DEBUG:
        cv2.imshow('thresh', thresh)
    return thresh
def approx(con, side_size):  # con为预先得到的最大轮廓
    num = 0.0005
    # 初始化时不需要太小，因为四边形所需的值并不很小
    ep = num * cv2.arcLength(con, True)
    con = cv2.approxPolyDP(con, ep, True)
    while True:
        if len(con) <= side_size:  # 防止程序崩溃设置的<=4
            break
        else:
            num = num * 1.5
            ep = num * cv2.arcLength(con, True)
            con = cv2.approxPolyDP(con, ep, True)
            continue

    return con

def contour_processed(binary):
    h,w = binary.shape
    img_center = w//2,h//2

    contours , _  = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result_contour = None
    closest_contour = None
    min_distance = float('inf')

    for cnt in contours:
        # area = cv2.contourArea(cnt)
        # if  not 40000 < area < 80000 :
        #     continue
        (cx,cy),(w,h),_ = cv2.minAreaRect(cnt)
        # if not 0.65 < w / h < 1.5:
        #     continue

        current_distance = np.sqrt((cx - img_center[0]) ** 2 + (cy - img_center[1]) ** 2)
        # print(current_distance,min_distance)
        if current_distance < min_distance:
            min_distance = current_distance
            closest_contour = cnt

    if closest_contour is not None:
        # print(cv2.contourArea(closest_contour))
        result_contour = approx(closest_contour, 4)

    return result_contour