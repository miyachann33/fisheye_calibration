import cv2
import numpy as np

img = cv2.imread("/home/user/images/1.jpg") #歪み補正したい画像のパス
h, w = img.shape[:2]

# 以下のKとDを得られた値に変更
K = np.array( [[340.59258135 ,  0.        , 548.37466433],
               [  0.         ,340.79339754, 550.00068578],
               [  0.         ,  0.        ,   1.        ]])
D = np.array([[-0.02413534, -0.00265511,  0.00394103, -0.00273779]])

newcameramtx, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0, (w, h))
undistorted = cv2.fisheye.undistortImage(img, K, D, None, newcameramtx)

# ==== 表示 ====
cv2.imshow("original", img)
cv2.imshow("undistorted", undistorted)
cv2.waitKey(0)
cv2.destroyAllWindows()