import os
import pdb
import numpy as np
import cv2
import time
import random
from copy import deepcopy
import json
import matplotlib.pyplot as plt
import gc
from scipy.spatial.transform import Rotation as R

def get_odom_json(odomjson_path):
    odom_tus_xyz_xyzw_list = []
    with open(odomjson_path, "r", encoding="utf-8") as file:
        try:
            for line in file:
                json_object = json.loads(line.strip())
                local_quat_xyzw = [json_object["local_quaternion_x"], json_object["local_quaternion_y"], json_object["local_quaternion_z"], json_object["local_quaternion_w"]]
                local_position = [json_object["local_position_x"], json_object["local_position_y"], json_object["local_position_z"]]
                odom_tus_xyz_xyzw = [int(json_object["timestamp_us"])]
                odom_tus_xyz_xyzw.extend([float(item) for item in local_position])
                odom_tus_xyz_xyzw.extend([float(item) for item in local_quat_xyzw])
                odom_tus_xyz_xyzw_list.append(odom_tus_xyz_xyzw)
        except json.JSONDecodeError as error:
            print("Error while reading the JSON file:", error)
    return odom_tus_xyz_xyzw_list

def homogeneous_matrix_to_pose(matrix):
    position = matrix[:3, 3]
    rotation_quat = R.from_matrix(matrix[:3, :3]).as_quat()
    return np.concatenate((position, rotation_quat))

def pose_to_homogeneous_matrix(pose):
    # x, y, z, qx, qy, qz, qw
    position = np.array(pose[:3])
    rotation_quat = pose[3:]
    rotation_matrix = R.from_quat(rotation_quat).as_matrix()

    homogeneous_matrix = np.eye(4)
    homogeneous_matrix[:3, :3] = rotation_matrix
    homogeneous_matrix[:3, 3] = position

    return homogeneous_matrix

def my_slerp(rotation1, rotation2, alpha):
    quat1 = rotation1.as_quat()
    quat2 = rotation2.as_quat()

    cos_half_theta = np.dot(quat1, quat2)
    if np.abs(cos_half_theta) >= 1.0:
        return rotation1
    if cos_half_theta < 0:  # 确保走最短路径
        quat2 = -quat2
        cos_half_theta = -cos_half_theta

    half_theta = np.arccos(cos_half_theta)
    sin_half_theta = np.sqrt(1 - cos_half_theta * cos_half_theta)

    if np.abs(sin_half_theta) < 1e-6:
        return rotation1

    ratio_a = np.sin((1 - alpha) * half_theta) / sin_half_theta
    ratio_b = np.sin(alpha * half_theta) / sin_half_theta
    
    interpolated_quaternion = (quat1 * ratio_a + quat2 * ratio_b)
    return R.from_quat(interpolated_quaternion)

def interpolate_pose(pose1, pose2, timestamp1, timestamp2, current_timestamp):
    alpha = (current_timestamp - timestamp1) / (timestamp2 - timestamp1)

    # Linear interpolation for position
    position1 = np.array(pose1[:3])
    position2 = np.array(pose2[:3])
    interpolated_position = (1 - alpha) * position1 + alpha * position2
    # print(position1)
    # print(position2)
    # print(interpolated_position)
    # pdb.set_trace()

    # SLERP interpolation for rotation
    rotation1 = R.from_quat(pose1[3:])
    rotation2 = R.from_quat(pose2[3:])
    interpolated_rotation = my_slerp(rotation1, rotation2, alpha).as_quat()
    # interpolated_rotation = 
    # print(pose1[3:])
    # print(interpolated_rotation)

    # x, y, z, qx, qy, qz, qw
    return np.concatenate((interpolated_position, interpolated_rotation))

def has_time_within_threshold(tuslist, tus0, threshold=1e5):
    def binary_search_left(tuslist, target):
        left, right = 0, len(tuslist)
        while left < right:
            mid = (left + right) // 2
            if float(tuslist[mid]) < target:
                left = mid + 1
            else:
                right = mid
        return left

    if not tuslist:
        return False, None
    
    target_time = float(tus0)
    
    min_time = target_time - threshold
    max_time = target_time + threshold
    
    left = binary_search_left(tuslist, min_time)
    for i in range(left, len(tuslist)):
        current_time = float(tuslist[i])
        if current_time > max_time:
            break
        if abs(current_time - target_time) <= threshold:
            return True, i
    
    return False, None

def get_station_pose(lidarposepath):
    import json
    mb_cnt = 0
    if os.path.exists(lidarposepath):
        with open(lidarposepath, "r", encoding="utf-8") as file:
            for line in file:
                json_object = json.loads(line.strip())
                if "lidarname" in json_object.keys() and json_object["lidarname"] == "img":
                    mb_cnt += 1
    posepath = ""
    if mb_cnt > 50:
        posepath = lidarposepath
    else:
        print("error")
        return None
    
    pose_tus_xyz_xyzw_list = [] # tum format
    with open(posepath, "r", encoding="utf-8") as file:
        for line in file:
            json_object = json.loads(line.strip())
            if "lidarname" not in json_object.keys() or json_object["lidarname"] == "img":
                pose_tus_xyz_xyzw = []
                pose_tus_xyz_xyzw.append(float(json_object['timestamp_us']))
                pose_tus_xyz_xyzw.append(float(json_object['local_position_x']))
                pose_tus_xyz_xyzw.append(float(json_object['local_position_y']))
                pose_tus_xyz_xyzw.append(float(json_object['local_position_z']))
                pose_tus_xyz_xyzw.append(float(json_object['local_quaternion_x']))
                pose_tus_xyz_xyzw.append(float(json_object['local_quaternion_y']))
                pose_tus_xyz_xyzw.append(float(json_object['local_quaternion_z']))
                pose_tus_xyz_xyzw.append(float(json_object['local_quaternion_w']))
                pose_tus_xyz_xyzw_list.append(pose_tus_xyz_xyzw)
    
    T_diffnorm_list = []
    tus_list = []
    for i in range(1, len(pose_tus_xyz_xyzw_list)):
        pose_xyz_xyzw0 = pose_tus_xyz_xyzw_list[i - 1][1:]
        T0 = pose_to_homogeneous_matrix(pose_xyz_xyzw0)
        pose_xyz_xyzw1 = pose_tus_xyz_xyzw_list[i][1:]
        T1 = pose_to_homogeneous_matrix(pose_xyz_xyzw1)
        T_diff = np.linalg.inv(T1)@T0
        T_diffnorm_list.append(np.linalg.norm(T_diff[0:3, 3]))
        tus_list.append(pose_tus_xyz_xyzw_list[i][0])
    T_diffnorm_list = np.array(T_diffnorm_list)
    tus_list = np.array(tus_list)
    sorted_indices = np.argsort(T_diffnorm_list)
    sorted_T_diffnorm_list = T_diffnorm_list[sorted_indices]
    sorted_tus_list = tus_list[sorted_indices]
    
    return sorted_tus_list[0: int(0.05*len(sorted_T_diffnorm_list))]


def get_sample_pose(lidarposepath, sample_dis = 0.5):
    import json
    mb_cnt = 0
    if os.path.exists(lidarposepath):
        with open(lidarposepath, "r", encoding="utf-8") as file:
            for line in file:
                json_object = json.loads(line.strip())
                if "lidarname" in json_object.keys() and json_object["lidarname"] == "img":
                    mb_cnt += 1
    posepath = ""
    if mb_cnt > 50:
        posepath = lidarposepath
    else:
        print("error")
        return None
    
    pose_tus_xyz_xyzw_list = [] # tum format
    with open(posepath, "r", encoding="utf-8") as file:
        for line in file:
            json_object = json.loads(line.strip())
            if "lidarname" not in json_object.keys() or json_object["lidarname"] == "img":
                pose_tus_xyz_xyzw = []
                pose_tus_xyz_xyzw.append(float(json_object['timestamp_us']))
                pose_tus_xyz_xyzw.append(float(json_object['local_position_x']))
                pose_tus_xyz_xyzw.append(float(json_object['local_position_y']))
                pose_tus_xyz_xyzw.append(float(json_object['local_position_z']))
                pose_tus_xyz_xyzw.append(float(json_object['local_quaternion_x']))
                pose_tus_xyz_xyzw.append(float(json_object['local_quaternion_y']))
                pose_tus_xyz_xyzw.append(float(json_object['local_quaternion_z']))
                pose_tus_xyz_xyzw.append(float(json_object['local_quaternion_w']))
                pose_tus_xyz_xyzw_list.append(pose_tus_xyz_xyzw)
    
    start = 10
    tus_list = []
    tus_list.append(pose_tus_xyz_xyzw_list[start][0])
    for i in range(start, len(pose_tus_xyz_xyzw_list)):
        pose_xyz_xyzw0 = pose_tus_xyz_xyzw_list[start][1:]
        T0 = pose_to_homogeneous_matrix(pose_xyz_xyzw0)
        pose_xyz_xyzw1 = pose_tus_xyz_xyzw_list[i][1:]
        T1 = pose_to_homogeneous_matrix(pose_xyz_xyzw1)
        T_diff = np.linalg.inv(T1)@T0
        if np.linalg.norm(T_diff[0:3, 3]) > sample_dis:
            tus_list.append(pose_tus_xyz_xyzw_list[i][0])
            start = i
    
    return tus_list

def world2camera(points_3d, T_w2b, T_b2c):
    points_3d_homo = np.hstack([points_3d, np.ones((points_3d.shape[0], 1))])
    points_cam_homo = (T_b2c @ (T_w2b @ points_3d_homo.T)).T
    points_cam = points_cam_homo[:, :3]
    
    return points_cam
