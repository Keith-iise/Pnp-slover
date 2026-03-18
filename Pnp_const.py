import numpy as np

# w , h = 85.13 , 75.43
w,h = 40.09,40.02
points_3D = [[-w//2, h//2, 0],#左上

            [-w//2, -h//2, 0],#左下

            [w//2, -h//2, 0],#右下

             [w//2, h//2, 0], #右上
              ]


# points_3D = [[-268.7, 0, 0], [0, 268.7, 0], [268.7, 0, 0], [0, -268.7, 0]]
points_3D = np.array(points_3D, dtype="double")
camera_matrix =  [[2.31084426e+03, 0.00000000e+00 ,1276/2],
 [0.00000000e+00, 2.31036910e+03, 720/2],
 [0.00000000e+00 ,0.00000000e+00 ,1.00000000e+00]]
camera_matrix = np.array(camera_matrix, dtype="double")

# dist = np.zeros((4, 1), dtype="double")
dist =  [[ 2.63753939e-01 ,-1.01361406e+01 , 9.96153665e-04 , 1.69072486e-03,
   7.28201403e+01]]
dist = np.array(dist, dtype="double")
