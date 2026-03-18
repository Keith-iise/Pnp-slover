import cv2
import numpy as np

from PnPSlove import *
from Camera.HKCamera import *
from Vision.identify import *
from Vision.Slove import *
from Vision.Draw_img import *




def main():

    cap = Camera(0)


    while True:
        frame = cap.get_img()
        # print(frame.shape)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV)
        binary = cv2.medianBlur(binary, 7)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        contours = sorted(contours, key=lambda cnts: cv2.contourArea(cnts, True), reverse=False)
        cnt = approx(contours[0], 4)
        if len(cnt) == 4:
            ret , A, B, C, D = track_points(cnt)
            if ret:
                draw_rect_points(frame, (A, B, C, D))
                ret, rvec, tvec = get_camera_matrix(frame, (A, B, C, D))

                draw_3D(frame, rvec, tvec)

        # cv2.imshow('binary', binary)
        cv2.imshow('frame', frame)
        if cv2.waitKey(10) & 0xff == 27:
            break



if __name__ == '__main__':
    data = [204, 240, -6, 36, 0, 0, 0, 255]

    # 转换为补码表示
    converted_data = [x & 0xFF for x in data]

    print(f"Original data: {data}")
    print(f"Converted data: {converted_data}")
    # main()







