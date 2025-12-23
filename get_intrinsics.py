#!/usr/bin/env python3
import os
import glob
import cv2
import numpy as np

def calibrate_fisheye_from_checkerboard(image_glob, checkerboard, square_size, visualize,):
    # 画像パス収集
    img_paths = sorted(glob.glob(image_glob))
    if len(img_paths) == 0:
        raise FileNotFoundError(f"No images found: {image_glob}")

    # 3D点（チェッカーボード座標系）: (N,1,3)
    objp = np.zeros((checkerboard[0] * checkerboard[1], 1, 3), np.float32)
    objp[:, 0, :2] = np.mgrid[0:checkerboard[0], 0:checkerboard[1]].T.reshape(-1, 2)
    objp *= float(square_size)

    objpoints = []  # list of (N,1,3)
    imgpoints = []  # list of (N,1,2)
    img_size = None

    # corner refinement
    subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-6)

    ok_count = 0
    for p in img_paths:
        img = cv2.imread(p)
        if img is None:
            print(f"[read fail] {p}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = gray.shape[::-1]  # (w,h)

        # チェッカーボード検出（魚眼でも通常のfindChessboardCornersでOKなことが多い）
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        ret, corners = cv2.findChessboardCorners(gray, checkerboard, flags)

        if not ret:
            print(f"[miss] {os.path.basename(p)}")
            continue

        # サブピクセル精密化
        corners = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), subpix_criteria)

        objpoints.append(objp.copy())
        imgpoints.append(corners.astype(np.float32))
        ok_count += 1
        print(f"[ok] {os.path.basename(p)}  corners={len(corners)}")

        if visualize:
            vis = img.copy()
            cv2.drawChessboardCorners(vis, checkerboard, corners, ret)
            cv2.imshow("corners", vis)
            cv2.waitKey(50)

    if visualize:
        cv2.destroyAllWindows()

    if ok_count < 5:
        raise RuntimeError(f"Not enough valid images. ok_count={ok_count} (need ~10+ ideally)")

    # fisheye calibration
    N_OK = len(objpoints)
    K = np.zeros((3, 3), dtype=np.float64)
    D = np.zeros((4, 1), dtype=np.float64)
    rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(N_OK)]
    tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(N_OK)]

    calib_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-8)
    # よく使うフラグ（必要に応じて調整）
    flags = (
        cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC |
        cv2.fisheye.CALIB_CHECK_COND |
        cv2.fisheye.CALIB_FIX_SKEW
    )

    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        objectPoints=objpoints,
        imagePoints=imgpoints,
        image_size=img_size,
        K=K,
        D=D,
        rvecs=rvecs,
        tvecs=tvecs,
        flags=flags,
        criteria=calib_criteria
    )

    print("\n=== Calibration Result (fisheye) ===")
    print(f"Used images: {ok_count}/{len(img_paths)}")
    print(f"Image size : {img_size}")
    print(f"RMS        : {rms}")
    print("K:\n", K)
    print("D:\n", D.reshape(-1))

    return rms, K, D, img_size

if __name__ == "__main__":   

    rms, K, D, img_size = calibrate_fisheye_from_checkerboard(
        image_glob= "/home/user/images/*.jpg",
        checkerboard=(9, 6),    # 内側交点数 (cols, rows)
        square_size=0.025,      # 1マスの大きさ[m]（不明なら 1.0 でもOK）
        visualize=True          # チェッカーボードの検出を見たいときTrue
    )