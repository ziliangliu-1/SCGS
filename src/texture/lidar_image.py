from numba import cuda
import numpy as np
from copy import deepcopy
import cv2

from src.utils.egopose_tools import pose_to_homogeneous_matrix, interpolate_pose, world2camera

def get_T_w2b(odom_tus_xyz_xyzw_list, tus):
    T_b2w = None
    for id in range(1,len(odom_tus_xyz_xyzw_list)):
        before_tus = float(odom_tus_xyz_xyzw_list[id-1][0])
        after_tus = float(odom_tus_xyz_xyzw_list[id][0])
        if before_tus < float(tus) and after_tus >= float(tus):
            pose1 = odom_tus_xyz_xyzw_list[id-1][1:]
            T1 = pose_to_homogeneous_matrix(pose1)
            pose2 = odom_tus_xyz_xyzw_list[id][1:]
            T2 = pose_to_homogeneous_matrix(pose2)
            pose = interpolate_pose(pose1, pose2, before_tus, after_tus, int(tus))
            T_b2w = pose_to_homogeneous_matrix(pose)
            break

    if T_b2w is None:
        raise ValueError(f"{tus} T_w2b is None")
    return np.linalg.inv(T_b2w), (T1, T2, before_tus, after_tus, tus)

def camera_to_pixel_with_intensities_and_mapping(points_camera, intensities, camera, world_points, device='cuda'):
    """
    Args:
        points_camera:(n,3)
        intensities:(n,3)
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
    valid_depth_mask = points_camera[:, 2] > 0.2
    valid_points = points_camera[valid_depth_mask]
    intensities = intensities[valid_depth_mask]
    world_points = world_points[valid_depth_mask]

    image_height=camera.getImageHeight()
    image_width=camera.getImageWidth()
    
    if len(valid_points) == 0:
        print("警告: 没有有效的点（所有点都在相机后方）")
        return np.zeros((image_height, image_width)), np.array([]), np.array([]), np.array([])
    
    # 2. 透视投影：3D -> 2D
    # [u, v, 1]^T = K * [X/Z, Y/Z, 1]^T
    X, Y, Z = valid_points[:, 0], valid_points[:, 1], valid_points[:, 2]

    u_v=camera.worldToImage(valid_points)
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
    else:
        depth_image, intensities_image, pixel_to_world_map=generate_depth_image(valid_pixel_u, valid_pixel_v, valid_depths, depth_image, intensities, intensities_image, pixel_to_world_map, world_points)
        max_val_mask = depth_image == np.finfo(np.float32).max
        depth_image[max_val_mask] = 0.0
        intensities_image[max_val_mask] = 0.0

        return depth_image, intensities_image, pixel_to_world_map

def generate_lidar_image(
    odom_tus_xyz_xyzw_list,
    mcamera_model,
    tus,
    world_points,
    intensities,
    delta_T_fake = np.eye(4),
    delta_t_fake = 0
    ):
    # body -> camera
    mcam_T_b2c = mcamera_model.getTb2cTransform()
    rotation = mcam_T_b2c.rotation
    camera_rotation = np.array([rotation.r00, rotation.r01, rotation.r02, 
                                rotation.r10, rotation.r11, rotation.r12,
                                rotation.r20, rotation.r21, rotation.r22]).reshape(3,3)
    camera_trans = np.array([mcam_T_b2c.tx, mcam_T_b2c.ty, mcam_T_b2c.tz]).reshape(3,)
    T_b2c = np.eye(4)
    T_b2c[:3, :3] = camera_rotation
    T_b2c[:3, 3] = camera_trans

    T_w2b_withfakedeltat, T_w2b_withfakedeltat_params = get_T_w2b(odom_tus_xyz_xyzw_list, tus + delta_t_fake)
    T_w2b_withfakedeltaTt = delta_T_fake @ T_w2b_withfakedeltat
    camera_points = world2camera(world_points.copy(), T_w2b_withfakedeltaTt, T_b2c) # world -> camera

    depth_image, intensities_image, pixel_to_world_map = camera_to_pixel_with_intensities_and_mapping(deepcopy(camera_points), deepcopy(intensities), deepcopy(mcamera_model), deepcopy(world_points))

    return depth_image, intensities_image, T_b2c, pixel_to_world_map, T_w2b_withfakedeltaTt, T_w2b_withfakedeltat_params


def refine_intensity_img(inten_img):
    """
    lidar强度图上色为黑白
    Args:
        inten_img liadr 强度图 (H,W)
    """
    equ = cv2.equalizeHist(inten_img) 
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(equ)
    return clahe_img

def enhance_image(img, gamma=1.5, clip_limit=2.0):
    """
    黑白强度图转RGB
    Args:
        img:黑白lidar 强度图
    """
    # 转换到HSV色彩空间
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:,:,2].astype(np.float32) / 255.0
    # 伽马校正调整亮度（核心公式）
    v_gamma = np.power(v_channel, 1/gamma)
    # CLAHE增强对比度
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8,8))
    v_clahe = clahe.apply(np.uint8(v_gamma*255))
    # 合并通道并转换回BGR
    hsv[:,:,2] = v_clahe
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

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

def visual_intensity(intensity,image,pixel_to_world_map):
    intensity[~( (pixel_to_world_map[:,:,2]>-8.30)&((pixel_to_world_map[:,:,2]<-6.30)) )]=0
    for v in range(intensity.shape[0]):
        for u in range(intensity[0].shape[0]):
            if intensity[v,u] > 0:
                color=intensity_to_rgb(intensity[v,u], 0.0, 20)
                cv2.circle(image, (u, v), 1, color, -1)
    
    return image
