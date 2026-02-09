from numba import cuda
import numpy as np
from copy import deepcopy
from tqdm import tqdm
import cv2

def visual_depth(depth, image, max_depth=None):
    mask = depth > 0
    if max_depth is not None:
        max_depth = min(max_depth, depth[mask].max())
    else:
        max_depth = depth[mask].max()
    depth[mask] = (depth[mask] - depth[mask].min())/(max_depth - depth[mask].min()) * 255
    depth = depth.astype(np.uint8)
    depth = cv2.applyColorMap(depth, cv2.COLORMAP_JET)
    image[mask] = depth[mask]

    return image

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