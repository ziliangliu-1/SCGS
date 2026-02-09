import sys
sys.path.append('./')

import matplotlib.pyplot as plt
import transforms3d as t3d
import os
import cv2
import shutil
import glob
import numpy as np
import json
from scipy.spatial.transform import Rotation as R
from pyquaternion import Quaternion
from pypcd4 import PointCloud
from numpy.lib.recfunctions import structured_to_unstructured
from tqdm import tqdm
from collections import OrderedDict
from copy import deepcopy
from numba import cuda

from src.optimize.interp_by_se3 import pose_interpolation_with_gradient
from src.texture.lidar_image import refine_intensity_img, enhance_image

class Camera:
    def __init__(self, width, height, K) -> None:
        self.width = width
        self.height = height
        self.K = K
        self.cx = float(K[0,2])
        self.cy = float(K[1,2])
        self.fx = float(K[0,0])
        self.fy = float(K[1,1])

    def camera2image(self,p3d):
        z = p3d[:,2:].T
        return (self.K @ (p3d.T) / z).T

def add_pose_perturbation_rpy(pose_matrix, x=0.2, y=0.2, z=0.2, roll_deg=1.0, 
                             pitch_deg=1.0, yaw_deg=1.0):
    if pose_matrix.shape != (4, 4):
        raise ValueError("位姿矩阵必须是4x4的齐次变换矩阵")
    
    # 提取原始位置和旋转
    original_position = pose_matrix[:3, 3]
    original_rotation = pose_matrix[:3, :3]
    
    # 创建RPY旋转矩阵
    rotation_perturbation = R.from_euler('xyz', [roll_deg, pitch_deg, yaw_deg], degrees=True).as_matrix()
    
    # 3. 应用扰动
    new_rotation = rotation_perturbation @ original_rotation
    new_position = original_position + np.array([x, y, z])
    
    # 4. 构建新矩阵
    perturbed_pose = np.eye(4)
    perturbed_pose[:3, :3] = new_rotation
    perturbed_pose[:3, 3] = new_position
    
    return perturbed_pose

def heading_position_to_mat(heading, position):
    quat = np.array([heading["w"], heading["x"], heading["y"], heading["z"]])
    pos = np.array([position["x"], position["y"], position["z"]])
    transform_matrix = t3d.affines.compose(np.array(pos),
                                           t3d.quaternions.quat2mat(quat),
                                           [1.0, 1.0, 1.0])
    return transform_matrix

def intensity_to_rgb(intensity: float, min_intensity: float, max_intensity: float):
    # Normalize the intensity to [0, 1]
    intensity = max(min(intensity, max_intensity), min_intensity)
    value = (intensity - min_intensity) / (max_intensity - min_intensity)
    value = max(min(value, 1.0), 0.0)  # Prevent going out of bounds

    # Define the RGB colors for interpolation
    NUM_COLORS = 4
    color = [(0, 0, 1), (0, 1, 0), (1, 1, 0), (1, 0, 0)]
    
    # Determine the indices between which we are interpolating
    fractBetween = 0
    if value <= 0:
        idx1 = idx2 = 0
    elif value >= 1:
        idx1 = idx2 = NUM_COLORS - 1
    else:
        value = value * (NUM_COLORS - 1)
        idx1 = int(value)  # Floor of value
        idx2 = idx1 + 1
        fractBetween = value - float(idx1)

    # Linear interpolation for each color channel
    r = ((color[idx2][0] - color[idx1][0]) * fractBetween + color[idx1][0]) * 255.0
    g = ((color[idx2][1] - color[idx1][1]) * fractBetween + color[idx1][1]) * 255.0
    b = ((color[idx2][2] - color[idx1][2]) * fractBetween + color[idx1][2]) * 255.0

    # Return the interpolated RGB values as a list of integers
    # return [int(r), int(g), int(b)]
    return [int(b), int(g), int(r)]

def visual_intensity(intensity,image,padding_size = 2):
    # alpha = 0.5
    # ori_image = image.copy()
    for v in range(intensity.shape[0]):
        for u in range(intensity[0].shape[0]):
            # if u % 2 == 0:
            #     continue
            if intensity[v,u] > 0:
                color = intensity_to_rgb(intensity[v,u], 0.0, 255)
                # cv2.circle(image, (u, v), padding_size, color, -1)
                image[v,u] = np.array(color)
    # image = cv2.addWeighted(image, 1 - alpha, ori_image, alpha, 0)
    return image

def camera_to_pixel_with_intensities_and_mapping(points_camera, intensities, camera, world_points, device='cuda'):
    """
    Args:
        points_camera:(n,3)
        intensities:(n,)
        camera: camera model
        world_points:(n,3)
    """
    @cuda.jit
    def cuda_depth_only_kernel(valid_pixel_u, valid_pixel_v, valid_depths, depth_image):
        idx = cuda.grid(1)
        if idx >= valid_pixel_u.shape[0]:
            return
        
        u_coord = valid_pixel_u[idx]
        v_coord = valid_pixel_v[idx]
        depth = valid_depths[idx]
        
        cuda.atomic.min(depth_image, (v_coord, u_coord), depth)

    @cuda.jit
    def cuda_intensity_kernel(valid_pixel_u, valid_pixel_v, valid_depths, intensities,
                            depth_image, intensities_image, pixel_to_world_map, world_points):
        idx = cuda.grid(1)
        if idx >= valid_pixel_u.shape[0]:
            return
        
        u_coord = valid_pixel_u[idx]
        v_coord = valid_pixel_v[idx]
        depth = valid_depths[idx]
        intensity = intensities[idx]
        
        if abs(depth_image[v_coord, u_coord] - depth) < 1e-4:
            intensities_image[v_coord, u_coord] = intensity
            pixel_to_world_map[v_coord, u_coord, 0] = world_points[idx, 0]
            pixel_to_world_map[v_coord, u_coord, 1] = world_points[idx, 1] 
            pixel_to_world_map[v_coord, u_coord, 2] = world_points[idx, 2]

    def generate_depth_image(valid_pixel_u, valid_pixel_v, valid_depths, depth_image, intensities, intensities_image, pixel_to_world_map, world_points):
        for u_coord,v_coord,depth,intensity,world_points in tqdm(zip(valid_pixel_u,valid_pixel_v,valid_depths,intensities,world_points)):
            if float(depth) < float(depth_image[v_coord, u_coord]):
                depth_image[v_coord, u_coord]=depth
                intensities_image[v_coord, u_coord] = intensity
                pixel_to_world_map[v_coord, u_coord, :] = world_points

        return depth_image, intensities_image, pixel_to_world_map

    # 1. 过滤掉Z<=0的点（相机后方的点）
    valid_depth_mask = points_camera[:, 2] > 0.1
    valid_points = points_camera[valid_depth_mask]
    intensities = intensities[valid_depth_mask]
    world_points = world_points[valid_depth_mask]

    image_height=camera.height
    image_width=camera.width
    
    if len(valid_points) == 0:
        print("警告: 没有有效的点（所有点都在相机后方）")
        return np.zeros((image_height, image_width)), np.array([]), np.array([]), np.array([])
    
    # 2. 透视投影：3D -> 2D
    # [u, v, 1]^T = K * [X/Z, Y/Z, 1]^T
    X, Y, Z = valid_points[:, 0], valid_points[:, 1], valid_points[:, 2]

    u_v=camera.camera2image(valid_points)
    pixel_u=u_v[:,0]
    pixel_v=u_v[:,1]
    pixel_u = np.round(pixel_u).astype(int)
    pixel_v = np.round(pixel_v).astype(int)
    
    # 4. 过滤图像边界内的点
    boundary_mask = (pixel_u >= 0) & (pixel_u < image_width) & \
                (pixel_v >= 0) & (pixel_v < image_height)
    
    valid_pixel_u = pixel_u[boundary_mask]
    valid_pixel_v = pixel_v[boundary_mask]
    valid_depths = Z[boundary_mask]
    intensities = intensities[boundary_mask]
    world_points = world_points[boundary_mask]

    # 5. 创建深度图
    # depth_image = np.zeros((image_height, image_width), dtype=np.float32)
    intensities_image = np.zeros((image_height, image_width), dtype=np.float32)
    depth_image = np.full((image_height, image_width), np.finfo(np.float32).max, dtype=np.float32)
    pixel_to_world_map = np.full((image_height, image_width, 3), np.finfo(np.float32).max, dtype=np.float32)

    if device == 'cuda':
        if len(valid_pixel_u) == 0:
            raise ValueError("没有点投影到图像边界内）")

        d_valid_pixel_u = cuda.to_device(valid_pixel_u)
        d_valid_pixel_v = cuda.to_device(valid_pixel_v)
        d_valid_depths = cuda.to_device(valid_depths)
        d_intensities = cuda.to_device(intensities)
        d_depth_image = cuda.to_device(depth_image)
        d_intensities_image = cuda.to_device(intensities_image)
        d_pixel_to_world_map = cuda.to_device(pixel_to_world_map)
        d_world_points = cuda.to_device(world_points)
        threads_per_block = 256
        blocks_per_grid = (len(valid_pixel_u) + threads_per_block - 1) // threads_per_block
        cuda_depth_only_kernel[blocks_per_grid, threads_per_block](
            d_valid_pixel_u, d_valid_pixel_v, d_valid_depths, d_depth_image
        )
        cuda.synchronize()
        cuda_intensity_kernel[blocks_per_grid, threads_per_block](
            d_valid_pixel_u, d_valid_pixel_v, d_valid_depths, d_intensities,
            d_depth_image, d_intensities_image, d_pixel_to_world_map, d_world_points
        )
        cuda.synchronize()
        depth_image = d_depth_image.copy_to_host()
        intensities_image = d_intensities_image.copy_to_host()
        pixel_to_world_map = d_pixel_to_world_map.copy_to_host()

        del d_valid_pixel_u,d_valid_pixel_v,d_valid_depths,d_intensities,d_depth_image,d_intensities_image,d_pixel_to_world_map,d_world_points

        max_val_mask = depth_image == np.finfo(np.float32).max
        depth_image[max_val_mask] = 0.0
        intensities_image[max_val_mask] = 0.0

        return depth_image, intensities_image, pixel_to_world_map
    elif device == 'cuda_2d':
        d_valid_pixel_u = cuda.to_device(valid_pixel_u)
        d_valid_pixel_v = cuda.to_device(valid_pixel_v)
        d_valid_depths = cuda.to_device(valid_depths)
        d_intensities = cuda.to_device(intensities)
        d_depth_image = cuda.to_device(depth_image)
        d_intensities_image = cuda.to_device(intensities_image)
        d_pixel_to_world_map = cuda.to_device(pixel_to_world_map)
        d_world_points = cuda.to_device(world_points)
        threads_per_block = 256
        blocks_per_grid = (len(valid_pixel_u) + threads_per_block - 1) // threads_per_block
        cuda_depth_only_kernel[blocks_per_grid, threads_per_block](
            d_valid_pixel_u, d_valid_pixel_v, d_valid_depths, d_depth_image
        )
        cuda.synchronize()
        cuda_intensity_kernel[blocks_per_grid, threads_per_block](
            d_valid_pixel_u, d_valid_pixel_v, d_valid_depths, d_intensities,
            d_depth_image, d_intensities_image, d_pixel_to_world_map, d_world_points
        )
        cuda.synchronize()
        depth_image = d_depth_image.copy_to_host()
        intensities_image = d_intensities_image.copy_to_host()
        pixel_to_world_map = d_pixel_to_world_map.copy_to_host()

        del d_valid_pixel_u,d_valid_pixel_v,d_valid_depths,d_intensities,d_depth_image,d_intensities_image,d_pixel_to_world_map,d_world_points

        max_val_mask = depth_image == np.finfo(np.float32).max
        depth_image[max_val_mask] = 0.0
        intensities_image[max_val_mask] = 0.0

        return depth_image, intensities_image, pixel_to_world_map, np.hstack([valid_pixel_u.reshape(-1,1),valid_pixel_v.reshape(-1,1)])
    else:
        depth_image, intensities_image, pixel_to_world_map=generate_depth_image(valid_pixel_u, valid_pixel_v, valid_depths, depth_image, intensities, intensities_image, pixel_to_world_map, world_points)
        max_val_mask = depth_image == np.finfo(np.float32).max
        depth_image[max_val_mask] = 0.0
        intensities_image[max_val_mask] = 0.0

        return depth_image, intensities_image, pixel_to_world_map

class Camera:
    def __init__(self, width, height, K) -> None:
        self.width = width
        self.height = height
        self.K = K
        self.cx = float(K[0,2])
        self.cy = float(K[1,2])
        self.fx = float(K[0,0])
        self.fy = float(K[1,1])

    def camera2image(self,p3d):
        z = p3d[:,2:].T
        return (self.K @ (p3d.T) / z).T

def render_intensity_rgb_image(uv, ori_image, points3d_lidar_intensity_rgb):
    uv = np.round(uv).astype(np.int32)
    image = np.zeros_like(ori_image)
    for (u,v),color in zip(uv,points3d_lidar_intensity_rgb):
        color = [int(color[0]),int(color[1]),int(color[2])]
        cv2.circle(image, (u, v), 1, color, -1)
    
    return image

def generate_intensity_rgb_image(pixel_to_world_map,intensities_image,curr_T_w2c,ori_image,curr_camera):
    mask = pixel_to_world_map[:,:,0]!=np.finfo(np.float32).max
    lidar_intensity = intensities_image[mask]
    lidar_xyz = pixel_to_world_map[mask]
    camera_lidar_xyz = (curr_T_w2c[:3,:3] @ lidar_xyz.T + curr_T_w2c[:3,3:]).T
    uv = curr_camera.camera2image(camera_lidar_xyz)[:,:2]

    points3d_lidar_intensity = refine_intensity_img(lidar_intensity.astype(np.uint8))[:,0]
    points3d_lidar_intensity_rgb = cv2.applyColorMap(points3d_lidar_intensity, cv2.COLORMAP_VIRIDIS)
    points3d_lidar_intensity_rgb = enhance_image(points3d_lidar_intensity_rgb)[:,0,:]

    return render_intensity_rgb_image(uv, ori_image.copy(), points3d_lidar_intensity_rgb)

def _get_lidar_time_id(lidar_timestamps:list[int], target_time:int):
    for id in range(0,len(lidar_timestamps)-1):
        before_time = lidar_timestamps[id]
        after_time = lidar_timestamps[id + 1]
        if before_time <= target_time and target_time <= after_time:
            return before_time, after_time, id, id+1
        
    return None,None,None,None

def get_bbox_time(lidar_timestamp,all_dynamic_bbox:dict):
    all_bbox_time = list(all_dynamic_bbox.keys())
    for id in range(0,len(all_bbox_time)-1):
        after_time = int(all_bbox_time[id+1])
        before_time = int(all_bbox_time[id])
        if before_time <= lidar_timestamp and lidar_timestamp <= after_time:
            return before_time,after_time
    return None,None

def remove_points_in_nuscenes_box(points, intensities, box_params):
    """
    从点云中移除nuScenes格式3D框内的点
    
    Args:
        points: numpy array (n, 4) - 点云坐标 [x, y, z, t]
        intensities: numpy array (n,) - 点云强度
        box_params: dict - nuScenes 3D框参数
            - translation: [x, y, z] 框中心点
            - size: [width, length, height] 框尺寸 (注意nuScenes格式!)
            - rotation: [w, x, y, z] 旋转四元数
    
    Returns:
        filtered_points: numpy array - 过滤后的点云
        filtered_intensities: numpy array - 过滤后的强度
        removed_indices: numpy array - 被移除点的索引
    """
    
    # 提取框参数
    center = np.array(box_params["translation"])
    size = np.array(box_params["size"])  # [width, length, height]
    rotation_quat = box_params["rotation"]  # [w, x, y, z]
    
    # nuScenes的size定义：[width, length, height]
    # 对应局部坐标系：[Y轴, X轴, Z轴]
    width = size[0]   # Y轴方向（左右）
    length = size[1]  # X轴方向（前后）
    height = size[2]  # Z轴方向（上下）
    
    # 重新组织为局部坐标系对应的尺寸 [X, Y, Z]
    local_size = np.array([length, width, height])
    
    # 提取点云的xyz坐标
    points_xyz = points[:, :3]  # (n, 3)
    
    # 将点云坐标转换到框的局部坐标系
    # 1. 平移：将点云移动到以框中心为原点的坐标系
    translated_points = points_xyz - center
    
    # 2. 旋转：使用四元数的逆旋转将点转换到框的局部坐标系
    # scipy的Rotation使用[x, y, z, w]格式，需要重新排列
    quat_scipy = [rotation_quat[1], rotation_quat[2], rotation_quat[3], rotation_quat[0]]
    rotation = R.from_quat(quat_scipy)
    
    # 使用逆旋转将点转换到框的局部坐标系
    local_points = rotation.inv().apply(translated_points)
    
    # 3. 判断点是否在框内
    # 在局部坐标系中，框是一个轴对齐的长方体，中心在原点
    # local_size = [length, width, height] 对应 [X, Y, Z] 轴
    half_size = local_size / 2.0
    
    # 检查每个点是否在框的边界内
    inside_x = np.abs(local_points[:, 0]) <= half_size[0]  # length方向
    inside_y = np.abs(local_points[:, 1]) <= half_size[1]  # width方向
    inside_z = np.abs(local_points[:, 2]) <= half_size[2]  # height方向
    
    # 点在框内当且仅当在所有三个维度上都在边界内
    inside_box = inside_x & inside_y & inside_z
    
    # 获取框外点的索引
    outside_indices = ~inside_box
    removed_indices = np.where(inside_box)[0]
    
    # 过滤点云和强度
    filtered_points = points[outside_indices]
    filtered_intensities = intensities[outside_indices]
    
    return filtered_points, filtered_intensities, removed_indices

def generate_map(root_file_path, dense_lidar=True, filter_dynamic=True, visual_pose=False):
    lidar_path = os.path.join(root_file_path, 'lidar')
    poses_path = os.path.join(lidar_path, 'poses.json')
    dynamic_bbox_json_path = os.path.join(root_file_path, 'annotations', 'cuboids', 'dynamic_bbox.json')

    with open(dynamic_bbox_json_path, 'r') as f:
        dynamic_bboxes = json.load(f)
        dynamic_bboxes = OrderedDict(sorted(dynamic_bboxes.items()))

    with open(os.path.join(lidar_path, 'timestamps.json'), 'r') as f:
        lidar_times = json.load(f)

    with open(poses_path,'r') as f:
        all_poses = json.load(f)

    all_lidar_path = glob.glob(os.path.join(lidar_path,'*.pcd'))
    all_lidar_path = sorted(all_lidar_path, key=lambda x:int(os.path.basename(x)[:-4]))

    all_world_points = []
    all_intensity = []
    for id, lidar_path in tqdm(enumerate(all_lidar_path),desc='generate_map',total=len(all_lidar_path)):
        if str(lidar_times[id]) in dynamic_bboxes:
            curr_frame_dynamic_bbox = dynamic_bboxes[str(lidar_times[id])]
        elif not dense_lidar:
            continue
        else:
            bbox_before_time, bbox_after_time = get_bbox_time(int(lidar_times[id]), dynamic_bboxes)
            if bbox_before_time is None:
                continue
            before_bbox = dynamic_bboxes[str(bbox_before_time)]
            after_bbox = dynamic_bboxes[str(bbox_after_time)]
            before_bbox = {v['instance_token']:v for v in before_bbox} 
            after_bbox = {v['instance_token']:v for v in after_bbox}

            curr_frame_dynamic_bbox = []
            for instance_token in before_bbox.keys():
                try:
                    curr_before_bbox = before_bbox[instance_token]
                    curr_after_bbox = after_bbox[instance_token]
                except:
                    continue

                q_before = curr_before_bbox['rotation']
                t_before = np.array(curr_before_bbox['translation']).reshape(3,1)
                r_before = R.from_quat([q_before[1], q_before[2], q_before[3], q_before[0]]).as_matrix()
                T_before = np.eye(4)
                T_before[:3,:3] = r_before
                T_before[:3,3:] = t_before

                q_after = curr_after_bbox['rotation']
                t_after = np.array(curr_after_bbox['translation']).reshape(3,1)
                r_after = R.from_quat([q_after[1], q_after[2], q_after[3], q_after[0]]).as_matrix()
                T_after = np.eye(4)
                T_after[:3,:3] = r_after
                T_after[:3,3:] = t_after

                curr_T,_ = pose_interpolation_with_gradient(T_before,T_after,bbox_before_time,bbox_after_time,lidar_times[id])
                curr_q = R.from_matrix(curr_T[:3,:3]).as_quat() # x y z w

                curr_frame_dynamic_bbox.append(deepcopy(curr_before_bbox))

                curr_frame_dynamic_bbox[-1]['rotation'] = list([curr_q[-1],curr_q[0],curr_q[1],curr_q[2]])
                curr_frame_dynamic_bbox[-1]['translation'] = list(curr_T[:3,3])

        pc = PointCloud.from_path(lidar_path)
        p_lidar = structured_to_unstructured(pc.pc_data[['x', 'y', 'z']])
        intensity = pc.pc_data['intensity']

        distance = np.sqrt(np.sum(p_lidar**2, axis=1))
        filter_mask = distance > 3.2
        p_lidar = p_lidar[filter_mask]
        intensity = intensity[filter_mask]

        curr_pose = all_poses[id]
        lidar_to_vehicle = curr_pose['lidar_to_vehicle']
        vehicle_to_world = curr_pose['vehicle_to_world']

        T_lidar_to_vehicle = heading_position_to_mat(lidar_to_vehicle['heading'],lidar_to_vehicle['position'])
        T_vehicle_to_world = heading_position_to_mat(vehicle_to_world['heading'],vehicle_to_world['position'])
        T_lidar_to_world = T_vehicle_to_world @ T_lidar_to_vehicle

        p_w = (T_lidar_to_world[:3,:3] @ p_lidar.T + T_lidar_to_world[:3,3:]).T

        if filter_dynamic:
            for dynamic_bbox_params in curr_frame_dynamic_bbox:
                p_w, intensity, _ = remove_points_in_nuscenes_box(p_w, intensity, dynamic_bbox_params)

        if visual_pose:
            p_w = np.vstack([p_w,T_lidar_to_world[:3,3]])
            intensity = np.hstack([intensity,np.array([255.])])

        all_world_points.append(p_w)
        all_intensity.append(intensity.reshape(-1,1))
    
    all_world_points = np.concatenate(all_world_points)
    all_intensity = np.concatenate(all_intensity)

    return all_world_points, all_intensity

def get_sample_id(images_path, camera_timestamps, lidar_timestamps, poses_lidar, min_distance=0.5):
    ret_id = []
    before_T_b2w = None

    for id in range(1,len(images_path)):
        camera_timestamp = camera_timestamps[id]

        before_time, after_time, before_id, after_id = _get_lidar_time_id(lidar_timestamps, camera_timestamp)
        if before_time is None:
            print(f'skip {camera_timestamp}')
            continue

        vehicle_to_world_before = poses_lidar[before_id]['vehicle_to_world']
        T_vehicle_to_world_before = heading_position_to_mat(vehicle_to_world_before['heading'],vehicle_to_world_before['position'])
        vehicle_to_world_after = poses_lidar[after_id]['vehicle_to_world']
        T_vehicle_to_world_after = heading_position_to_mat(vehicle_to_world_after['heading'],vehicle_to_world_after['position'])

        T_b2w, _ = pose_interpolation_with_gradient(T_vehicle_to_world_before,T_vehicle_to_world_after,before_time,after_time,camera_timestamp)

        if before_T_b2w is None:
            ret_id.append(id)
            before_T_b2w = T_b2w
        else:
            distance = np.sum((before_T_b2w[:3,3] - T_b2w[:3,3])**2)**0.5
            if distance >= min_distance:
                ret_id.append(id)
                before_T_b2w = T_b2w

    return ret_id

def get_inter_poses(images_path, camera_timestamps, lidar_timestamps, poses_lidar, min_distance=0.2):
    # ret_id = []
    before_camera_timestamp = None
    before_T_b2w = None
    ret_inter_pose = []

    for id in range(1,len(images_path)):
        camera_timestamp = camera_timestamps[id]

        before_time, after_time, before_id, after_id = _get_lidar_time_id(lidar_timestamps, camera_timestamp)
        if before_time is None:
            print(f'skip {camera_timestamp}')
            continue

        vehicle_to_world_before = poses_lidar[before_id]['vehicle_to_world']
        T_vehicle_to_world_before = heading_position_to_mat(vehicle_to_world_before['heading'],vehicle_to_world_before['position'])
        vehicle_to_world_after = poses_lidar[after_id]['vehicle_to_world']
        T_vehicle_to_world_after = heading_position_to_mat(vehicle_to_world_after['heading'],vehicle_to_world_after['position'])

        T_b2w, _ = pose_interpolation_with_gradient(T_vehicle_to_world_before,T_vehicle_to_world_after,before_time,after_time,camera_timestamp)

        if before_T_b2w is None:
            before_camera_timestamp = camera_timestamp
            before_T_b2w = T_b2w
        else:
            distance = np.sum((before_T_b2w[:3,3] - T_b2w[:3,3])**2)**0.5
            if distance >= min_distance:
                target_t = (camera_timestamp + before_camera_timestamp) / 2
                target_T_b2w, _ = pose_interpolation_with_gradient(before_T_b2w, T_b2w, before_camera_timestamp, camera_timestamp, target_t)
                ret_inter_pose.append(
                    [target_t, target_T_b2w]
                    )
                before_camera_timestamp = camera_timestamp
                before_T_b2w = T_b2w

    return ret_inter_pose

