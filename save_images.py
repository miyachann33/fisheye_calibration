import rospy
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
import os
import numpy as np
import time

# 保存用の変数
fisheye_image = None

# 画像を保存するディレクトリ
save_dir = "/home/user/images"  # 画像を保存する場所

# 画像保存用のカウンター
image_counter = 0

# コールバック関数
def fisheye_callback(msg):
    global fisheye_image, image_counter
    try:
        bridge = CvBridge()
        fisheye_image = bridge.imgmsg_to_cv2(msg, "bgr8")
        
        # 画像を保存
        if fisheye_image is not None:
            image_path = os.path.join(save_dir, f"{image_counter}.jpg")
            cv2.imwrite(image_path, fisheye_image)
            rospy.loginfo(f"Saved fisheye image: {image_path}")

    except Exception as err:
        rospy.logerr(err)

    # カウンターを更新
    image_counter += 1
    rospy.sleep(3)

def main():
    rospy.init_node('image_saver', anonymous=True)
    rospy.Subscriber("/torobo/head/insta360/camera/color/image_raw", Image, fisheye_callback) #カメラから画像取得

    # 保存ディレクトリの存在確認と作成
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    rospy.loginfo("Image saving node started...")
    
    # 無限ループに入る
    rospy.spin()

if __name__ == '__main__':
    main()