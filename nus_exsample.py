import sys
sys.path.append('./')
import cv2
import io
import os
import json
import glob
import torch
import numpy as np
import tqdm
import tyro
from copy import deepcopy

from src.utils.nuscenes_tools import (Camera, 
                                      visual_intensity, 
                                      camera_to_pixel_with_intensities_and_mapping,
                                      generate_map, 
                                      _get_lidar_time_id, 
                                      generate_intensity_rgb_image,
                                      heading_position_to_mat,
                                      add_pose_perturbation_rpy,
                                      get_sample_id,
                                      get_inter_poses
                                      )
from src.optimize.interp_by_se3 import pose_interpolation_with_gradient

from src.match.matcher import make_matching_plot_with_numbers, filter_match_points_largest_cliques
from src.optimize.solver import update_GN_multiview_withtimediff_pinhole

from src.texture.lidar_image import refine_intensity_img
from src.match.matcher_lightglue import get_match_points

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

from src.gs.gsplat.start import Runner
from typing_extensions import Literal, assert_never
from src.gs.gsplat.utils import knn, rgb_to_sh

from gsplat.optimizers import SelectiveAdam
from gsplat.strategy import DefaultStrategy, MCMCStrategy

def render_inter_poses(
        intrinsics,
        world_points, 
        intensity,
        images_path, 
        camera_timestamps, 
        lidar_timestamps, 
        poses_camera2body, 
        poses_lidar, 
        render_inter_poses_image_dir, 
        width, 
        height, 
        min_distance=0.1):
    os.makedirs(render_inter_poses_image_dir,exist_ok=True)

    inter_poses = get_inter_poses(images_path, camera_timestamps, lidar_timestamps, poses_lidar, min_distance=min_distance)
    for id in range(len(inter_poses)):
        camera_timestamp = inter_poses[id][0]
        before_time, after_time, before_id, after_id = _get_lidar_time_id(lidar_timestamps, camera_timestamp)
        vehicle_to_world_before = poses_lidar[before_id]['vehicle_to_world']
        T_vehicle_to_world_before = heading_position_to_mat(vehicle_to_world_before['heading'],vehicle_to_world_before['position'])
        vehicle_to_world_after = poses_lidar[after_id]['vehicle_to_world']
        T_vehicle_to_world_after = heading_position_to_mat(vehicle_to_world_after['heading'],vehicle_to_world_after['position'])
        T_w2b_before = np.linalg.inv(T_vehicle_to_world_before)
        T_w2b_after = np.linalg.inv(T_vehicle_to_world_after)

        T_w2b, _ = pose_interpolation_with_gradient(T_w2b_before, T_w2b_after, before_time, after_time, camera_timestamp)
        inter_poses[id][1] = np.linalg.inv(T_w2b)
        c2v = poses_camera2body[0]
        T_c2v = heading_position_to_mat(c2v['heading'],c2v['position'])
        T_b2c = np.linalg.inv(T_c2v)
        T_w2c = T_b2c @ T_w2b
        p_c = (T_w2c[:3,:3] @ world_points.T + T_w2c[:3,3:]).T

        curr_K = np.array(
            [
                [intrinsics['fx'],0,intrinsics['cx']],
                [0,intrinsics['fy'],intrinsics['cy']],
                [0,0,1]
            ]
        )
        curr_camera = Camera(width, height, curr_K)

        depth_image, intensities_hw, pixel_to_world_map = camera_to_pixel_with_intensities_and_mapping(p_c.copy(),intensity.copy(),curr_camera,world_points.copy())
        intensities_image= (intensities_hw / intensities_hw.max()*255).astype(np.uint8)
        intensities_rgb_image = generate_intensity_rgb_image(pixel_to_world_map.copy(), intensities_image.copy(), T_w2c.copy(),  np.zeros((height, width, 3)),curr_camera)
        intensities_rgb_image = intensities_rgb_image.astype(np.uint8)
        intensities_gray_image = cv2.cvtColor(intensities_rgb_image, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(os.path.join(render_inter_poses_image_dir,f'{id}.jpg'), intensities_gray_image)

    return inter_poses

def opt_extrinsic(
    images_path,
    camera_timestamps,
    lidar_timestamps,
    poses_lidar,
    save_dir,
    world_points, 
    intensity,
    delta_T_fake,
    delta_t_fake,
    poses_camera2body,
    intrinsics,
    numsteps = 50,
    min_distance = 0.2,
):
    root_save_path = save_dir
    print(root_save_path)
    os.makedirs(root_save_path,exist_ok=True)

    source_points_list = []
    target_points_list = []
    T_b2c_list = []
    T_w2b_fake_list = []
    T_w2b_fake_params_list = []
    p_w_list = []

    # for id in tqdm(range(1,len(images_path),1),desc='visualization_calib'):
    for id in tqdm.tqdm(get_sample_id(images_path, camera_timestamps, lidar_timestamps, poses_lidar, min_distance=min_distance),desc='visualization_calib'):
        ##############################################################################################################
        ### generate lidar texture image
        ##############################################################################################################
        image_path = images_path[id]
        camera_timestamp = camera_timestamps[id]

        before_time, after_time, before_id, after_id = _get_lidar_time_id(lidar_timestamps, camera_timestamp)
        if before_time is None:
            print(f'skip {camera_timestamp}')
            continue
        
        vehicle_to_world_before = poses_lidar[before_id]['vehicle_to_world']
        T_vehicle_to_world_before = heading_position_to_mat(vehicle_to_world_before['heading'],vehicle_to_world_before['position'])
        vehicle_to_world_after = poses_lidar[after_id]['vehicle_to_world']
        T_vehicle_to_world_after = heading_position_to_mat(vehicle_to_world_after['heading'],vehicle_to_world_after['position'])
        T_w2b_before = np.linalg.inv(T_vehicle_to_world_before)
        T_w2b_after = np.linalg.inv(T_vehicle_to_world_after)

        T_w2b_withfakedeltat, _ = pose_interpolation_with_gradient(T_w2b_before,T_w2b_after,before_time,after_time,camera_timestamp + delta_t_fake)
        T_w2b_fake_params = [T_w2b_before,T_w2b_after,before_time,after_time,camera_timestamp + delta_t_fake]
        T_w2b_fake = delta_T_fake @ T_w2b_withfakedeltat

        ori_image = cv2.imread(image_path)
        h, w, _ = ori_image.shape

        c2v = poses_camera2body[0]
        T_c2v = heading_position_to_mat(c2v['heading'],c2v['position'])
        T_b2c = np.linalg.inv(T_c2v)

        p_vehicle = (T_w2b_fake[:3,:3] @ world_points.T + T_w2b_fake[:3,3:]).T
        p_c = (T_b2c[:3,:3] @ p_vehicle.T + T_b2c[:3,3:]).T

        curr_T_w2c = T_b2c @ T_w2b_fake

        curr_K = np.array(
            [
                [intrinsics['fx'],0,intrinsics['cx']],
                [0,intrinsics['fy'],intrinsics['cy']],
                [0,0,1]
            ]
        )
        curr_camera = Camera(w, h, curr_K)

        os.makedirs(os.path.join(root_save_path,'lidar_texture',str(id)),exist_ok=True)
        os.makedirs(os.path.join(root_save_path,'match',str(id)),exist_ok=True)

        cv2.imwrite(os.path.join(root_save_path,'match',str(id),'1.jpg'), ori_image)

        depth_image, intensities_hw, pixel_to_world_map = camera_to_pixel_with_intensities_and_mapping(p_c.copy(),intensity.copy(),curr_camera,world_points.copy())
        intensities_image= (intensities_hw / intensities_hw.max()*255).astype(np.uint8)
        intensities_image_origin = refine_intensity_img(deepcopy(intensities_image))
        intensities_rgb_image = generate_intensity_rgb_image(pixel_to_world_map.copy(),intensities_image.copy(),curr_T_w2c.copy(),np.zeros_like(ori_image),curr_camera)
        cv2.imwrite(os.path.join(root_save_path,'match',str(id),'3.jpg'), intensities_rgb_image)
        intensities_gray_image = cv2.cvtColor(intensities_rgb_image, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(os.path.join(root_save_path,'match',str(id),'2.jpg'), intensities_gray_image)
        cv2.imwrite(os.path.join(root_save_path,'lidar_texture',str(id),'projected.jpg'), visual_intensity(deepcopy(intensities_image), deepcopy(ori_image), deepcopy(pixel_to_world_map)))


        ##############################################################################################################
        ### lidar match to camera
        ##############################################################################################################
        match_folder = os.path.join(root_save_path,'match',str(id))
        lidar_texture_savefolder = os.path.join(root_save_path,'lidar_texture',str(id))

        mkpts_camera, mkpts_lidar = get_match_points(os.path.join(root_save_path,'match',str(id),'1.jpg'),
                                                    os.path.join(root_save_path,'match',str(id),'3.jpg')
                                                    )
        # TODO:暂时转为整数
        mkpts_camera = np.round(mkpts_camera)
        mkpts_lidar = np.round(mkpts_lidar)

        mask = pixel_to_world_map != np.finfo(np.float32).max
        points_mask = mask[mkpts_lidar[:,1].astype(np.int32),mkpts_lidar[:,0].astype(np.int32)]
        points_mask = points_mask[:,0]
        mkpts_camera = mkpts_camera[points_mask]
        mkpts_lidar = mkpts_lidar[points_mask]

        make_matching_plot_with_numbers(deepcopy(ori_image), deepcopy(intensities_rgb_image), deepcopy(mkpts_camera), deepcopy(mkpts_lidar), os.path.join(lidar_texture_savefolder,'matched.jpg'))

        if len(mkpts_camera) < 10:
            print(f"skip {int(id)} because not enough match points")
            continue

        ##############################################################################################################
        ### filter error match pair
        ##############################################################################################################
        ocam_width, ocam_height, _ = ori_image.shape
        img_center = np.array([ocam_width / 2, ocam_height / 2])
        center_roi = np.array([img_center[0] - ocam_width / 4, img_center[1] - ocam_height / 4, img_center[0] + ocam_width / 4, img_center[1] + ocam_height / 4])
        mkpts_camera_roi, mkpts_lidar_roi = [], []
        mkpts_camera_notroi, mkpts_lidar_notroi = [], []
        for mkpt_camera, mkpt_lidar in zip(mkpts_camera, mkpts_lidar):
            if mkpt_camera[0] >= center_roi[0] and mkpt_camera[0] <= center_roi[2] and mkpt_camera[1] >= center_roi[1] and mkpt_camera[1] <= center_roi[3]:
                mkpts_camera_roi.append(mkpt_camera)
                mkpts_lidar_roi.append(mkpt_lidar)
            else:
                mkpts_camera_notroi.append(mkpt_camera)
                mkpts_lidar_notroi.append(mkpt_lidar)
        
        mkpts_camera_roi = np.array(mkpts_camera_roi)
        mkpts_lidar_roi = np.array(mkpts_lidar_roi)
        mkpts_camera0 = None
        mkpts_lidar0 = None
        if len(mkpts_camera_roi) > 10:
            mkpts_camera0, mkpts_lidar0 = filter_match_points_largest_cliques(deepcopy(mkpts_camera_roi), deepcopy(mkpts_lidar_roi), d_cmp=1,t_cmp=np.exp(-1/2))
            mkpts_camera_notroi = np.array(mkpts_camera_notroi)
            mkpts_lidar_notroi = np.array(mkpts_lidar_notroi)
        mkpts_camera1 = None
        mkpts_lidar1 = None
        if len(mkpts_camera_roi) > 10:
            mkpts_camera1, mkpts_lidar1 = filter_match_points_largest_cliques(deepcopy(mkpts_camera_notroi), deepcopy(mkpts_lidar_notroi), d_cmp=1,t_cmp=np.exp(-1/8))
        
        if mkpts_camera0 is not None and mkpts_camera1 is not None:
            mkpts_camera = np.concatenate((mkpts_camera0, mkpts_camera1))
            mkpts_lidar = np.concatenate((mkpts_lidar0, mkpts_lidar1))
        elif mkpts_camera0 is not None:
            mkpts_camera = mkpts_camera0
            mkpts_lidar = mkpts_lidar0
        elif mkpts_camera1 is not None:
            mkpts_camera = mkpts_camera1
            mkpts_lidar = mkpts_lidar1
        else:
            print(f"skip {int(id)} because not enough match points")
            continue

        p_w = pixel_to_world_map[mkpts_lidar[:,1].astype(np.int32), mkpts_lidar[:,0].astype(np.int32)]
        p_c = (curr_T_w2c[:3,:3] @ p_w.T + curr_T_w2c[:3,3:]).T
        uv = curr_camera.camera2image(p_c)[:,:2] # uv
        uv = np.round(uv)
        print(np.abs((uv - mkpts_lidar)).max(),np.abs((uv - mkpts_lidar)).min())
        mask=((np.abs((uv - mkpts_lidar)).sum(1))<1)
        mkpts_lidar = mkpts_lidar[mask]
        mkpts_camera = mkpts_camera[mask]
        uv = uv[mask]
        p_w = p_w[mask]
        print(np.abs((uv - mkpts_lidar)).max(),np.abs((uv - mkpts_lidar)).min())
        if len(mkpts_camera) < 10:
            print(f"skip {int(id)} because not enough match points")
            continue

        print(f"match paris after filter: {len(mkpts_camera)}")
        initial_error1 = np.sqrt(((mkpts_camera - mkpts_lidar)**2).sum(axis=1)).mean()
        print(f"match error after filter: {initial_error1:.3f} pixel")
        make_matching_plot_with_numbers(deepcopy(ori_image), deepcopy(intensities_rgb_image), deepcopy(mkpts_camera), deepcopy(mkpts_lidar), os.path.join(lidar_texture_savefolder,"matchedfiltered.jpg"))
        ##############################################################################################################
        ### get optimize input
        ##############################################################################################################
        source_points = deepcopy(mkpts_lidar)
        target_points = deepcopy(mkpts_camera)
        
        source_points_list.append(source_points)
        target_points_list.append(target_points)
        T_b2c_list.append(T_b2c.copy())
        T_w2b_fake_list.append(T_w2b_fake.copy())
        T_w2b_fake_params_list.append(T_w2b_fake_params)
        p_w_list.append(p_w.copy())

    delta_T_opt = np.eye(4)
    delta_t_opt = 0
    for step_i in range(numsteps):
        delta_T_opt, delta_t_opt = update_GN_multiview_withtimediff_pinhole(
            deepcopy(curr_camera),
            deepcopy(source_points_list), 
            deepcopy(target_points_list),
            deepcopy(T_b2c_list), 
            deepcopy(T_w2b_fake_list),
            deepcopy(p_w_list),
            deepcopy(T_w2b_fake_params_list),
            deepcopy(delta_T_fake),
            deepcopy(delta_T_opt),
            deepcopy(delta_t_opt))
        source_points_list = []
        for p_w, T_w2b_fake, T_b2c, (T1, T2, t1, t2, t_withfakedeltat) in zip(p_w_list, T_w2b_fake_list, T_b2c_list, T_w2b_fake_params_list):
            T_w2b_changedeltat, _ = pose_interpolation_with_gradient(T1, T2, t1, t2, t_withfakedeltat + delta_t_opt)
            curr_T_w2c = T_b2c @ delta_T_opt @ delta_T_fake @ T_w2b_changedeltat
            p_c = (curr_T_w2c[:3,:3] @ p_w.T + curr_T_w2c[:3,3:]).T
            source_points = curr_camera.camera2image(p_c)[:,:2]
            source_points_list.append(deepcopy(source_points))

    np.save(os.path.join(root_save_path, 'delta_T_opt.npy'), delta_T_opt)
    np.save(os.path.join(root_save_path, 't_opt.npy'), np.array([delta_t_opt]))

@dataclass
class Config:
    # calib 
    noise_x : float = 0.0
    noise_y : float = 0.0
    noise_z : float = 0.0
    noise_roll : float = 0.0
    noise_pitch : float = 0.0
    noise_yaw : float = 0.0
    noise_t : int = 0
    numsteps : int = 100
    camera_name : str = "CAM_FRONT"
    result_lidar_dir: str = "results/lidar"

    width : int = 1600
    height : int = 900
    epochs : int = 2

    sequence_id: str = "000"
    delta_T_path: str = None
    delta_t_path: str = None

    # Disable viewer
    disable_viewer: bool = False
    # Path to the .pt files. If provide, it will skip training and run evaluation only.
    ckpt: Optional[List[str]] = None
    # Name of compression strategy to use
    compression: Optional[Literal["png"]] = None
    # Render trajectory path
    render_traj_path: str = "interp"

    # Path to the Mip-NeRF 360 dataset
    data_dir: str = "data"
    # Downsample factor for the dataset
    data_factor: int = 4
    # Directory to save results
    result_dir: str = "results"
    # Every N images there is a test image
    test_every: int = 8
    # Random crop size for training  (experimental)
    patch_size: Optional[int] = None
    # A global scaler that applies to the scene size related parameters
    global_scale: float = 1.0
    # Normalize the world space
    normalize_world_space: bool = True
    # Camera model
    camera_model: Literal["pinhole", "ortho", "fisheye"] = "pinhole"

    # Port for the viewer server
    port: int = 8080

    # Batch size for training. Learning rates are scaled automatically
    batch_size: int = 1
    # A global factor to scale the number of training steps
    steps_scaler: float = 1.0

    # Number of training steps
    max_steps: int = 30_000
    # Steps to evaluate the model
    eval_steps: List[int] = field(default_factory=lambda: [7_000, 30_000])
    # Steps to save the model
    save_steps: List[int] = field(default_factory=lambda: [7_000, 30_000])
    # Whether to save ply file (storage size can be large)
    save_ply: bool = False
    # Steps to save the model as ply
    ply_steps: List[int] = field(default_factory=lambda: [7_000, 30_000])
    # Whether to disable video generation during training and evaluation
    disable_video: bool = False

    # Initialization strategy
    init_type: str = "sfm"
    # Initial number of GSs. Ignored if using sfm
    init_num_pts: int = 100_000
    # Initial extent of GSs as a multiple of the camera extent. Ignored if using sfm
    init_extent: float = 3.0
    # Degree of spherical harmonics
    sh_degree: int = 3
    # Turn on another SH degree every this steps
    sh_degree_interval: int = 1000
    # Initial opacity of GS
    init_opa: float = 0.1
    # Initial scale of GS
    init_scale: float = 1.0
    # Weight for SSIM loss
    ssim_lambda: float = 0.2

    # Near plane clipping distance
    near_plane: float = 0.01
    # Far plane clipping distance
    far_plane: float = 1e10

    # Strategy for GS densification
    strategy: Union[DefaultStrategy, MCMCStrategy] = field(
        default_factory=DefaultStrategy
    )
    # Use packed mode for rasterization, this leads to less memory usage but slightly slower.
    packed: bool = False
    # Use sparse gradients for optimization. (experimental)
    sparse_grad: bool = False
    # Use visible adam from Taming 3DGS. (experimental)
    visible_adam: bool = False
    # Anti-aliasing in rasterization. Might slightly hurt quantitative metrics.
    antialiased: bool = False

    # Use random background for training to discourage transparency
    random_bkgd: bool = False

    # LR for 3D point positions
    means_lr: float = 1.6e-4
    # LR for Gaussian scale factors
    scales_lr: float = 5e-3
    # LR for alpha blending weights
    opacities_lr: float = 5e-2
    # LR for orientation (quaternions)
    quats_lr: float = 1e-3
    # LR for SH band 0 (brightness)
    sh0_lr: float = 2.5e-3
    # LR for higher-order SH (detail)
    shN_lr: float = 2.5e-3 / 20

    # Opacity regularization
    opacity_reg: float = 0.0
    # Scale regularization
    scale_reg: float = 0.0

    # Enable camera optimization.
    pose_opt: bool = False
    # Learning rate for camera optimization
    pose_opt_lr: float = 1e-5
    # Regularization for camera optimization as weight decay
    pose_opt_reg: float = 1e-6
    # Add noise to camera extrinsics. This is only to test the camera pose optimization.
    pose_noise: float = 0.0

    # Enable appearance optimization. (experimental)
    app_opt: bool = False
    # Appearance embedding dimension
    app_embed_dim: int = 16
    # Learning rate for appearance optimization
    app_opt_lr: float = 1e-3
    # Regularization for appearance optimization as weight decay
    app_opt_reg: float = 1e-6

    # Enable bilateral grid. (experimental)
    use_bilateral_grid: bool = False
    # Shape of the bilateral grid (X, Y, W)
    bilateral_grid_shape: Tuple[int, int, int] = (16, 16, 8)

    # Enable depth loss. (experimental)
    depth_loss: bool = False
    # Weight for depth loss
    depth_lambda: float = 1e-2

    # Dump information to tensorboard every this steps
    tb_every: int = 100
    # Save training images to tensorboard
    tb_save_image: bool = False

    lpips_net: Literal["vgg", "alex"] = "alex"

    # 3DGUT (uncented transform + eval 3D)
    with_ut: bool = False
    with_eval3d: bool = False

    # Whether use fused-bilateral grid
    use_fused_bilagrid: bool = False

    def adjust_steps(self, factor: float):
        self.eval_steps = [int(i * factor) for i in self.eval_steps]
        self.save_steps = [int(i * factor) for i in self.save_steps]
        self.ply_steps = [int(i * factor) for i in self.ply_steps]
        self.max_steps = int(self.max_steps * factor)
        self.sh_degree_interval = int(self.sh_degree_interval * factor)

        strategy = self.strategy
        if isinstance(strategy, DefaultStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.reset_every = int(strategy.reset_every * factor)
            strategy.refine_every = int(strategy.refine_every * factor)
        elif isinstance(strategy, MCMCStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.refine_every = int(strategy.refine_every * factor)
        else:
            assert_never(strategy)

def checker_image(image0_path, image1_path, threshold=10, save_result_path = None):
    mkpts_camera, mkpts_lidar = get_match_points(image0_path, image1_path)
    mkpts_camera = np.round(mkpts_camera)
    mkpts_lidar = np.round(mkpts_lidar)
    
    ori_image = cv2.imread(image0_path)
    intensities_rgb_image = cv2.imread(image1_path)

    ocam_width, ocam_height, _ = ori_image.shape
    img_center = np.array([ocam_width / 2, ocam_height / 2])
    center_roi = np.array([img_center[0] - ocam_width / 4, img_center[1] - ocam_height / 4, img_center[0] + ocam_width / 4, img_center[1] + ocam_height / 4])
    mkpts_camera_roi, mkpts_lidar_roi = [], []
    mkpts_camera_notroi, mkpts_lidar_notroi = [], []
    for mkpt_camera, mkpt_lidar in zip(mkpts_camera, mkpts_lidar):
        if mkpt_camera[0] >= center_roi[0] and mkpt_camera[0] <= center_roi[2] and mkpt_camera[1] >= center_roi[1] and mkpt_camera[1] <= center_roi[3]:
            mkpts_camera_roi.append(mkpt_camera)
            mkpts_lidar_roi.append(mkpt_lidar)
        else:
            mkpts_camera_notroi.append(mkpt_camera)
            mkpts_lidar_notroi.append(mkpt_lidar)

    mkpts_camera_roi = np.array(mkpts_camera_roi)
    mkpts_lidar_roi = np.array(mkpts_lidar_roi)
    mkpts_camera0 = None
    mkpts_lidar0 = None
    if len(mkpts_camera_roi) > 10:
        mkpts_camera0, mkpts_lidar0 = filter_match_points_largest_cliques(deepcopy(mkpts_camera_roi), deepcopy(mkpts_lidar_roi), d_cmp=1,t_cmp=np.exp(-1/2))
        mkpts_camera_notroi = np.array(mkpts_camera_notroi)
        mkpts_lidar_notroi = np.array(mkpts_lidar_notroi)
    mkpts_camera1 = None
    mkpts_lidar1 = None
    if len(mkpts_camera_roi) > 10:
        mkpts_camera1, mkpts_lidar1 = filter_match_points_largest_cliques(deepcopy(mkpts_camera_notroi), deepcopy(mkpts_lidar_notroi), d_cmp=1,t_cmp=np.exp(-1/8))

    if mkpts_camera0 is not None and mkpts_camera1 is not None:
        mkpts_camera = np.concatenate((mkpts_camera0, mkpts_camera1))
        mkpts_lidar = np.concatenate((mkpts_lidar0, mkpts_lidar1))
    elif mkpts_camera0 is not None:
        mkpts_camera = mkpts_camera0
        mkpts_lidar = mkpts_lidar0
    elif mkpts_camera1 is not None:
        mkpts_camera = mkpts_camera1
        mkpts_lidar = mkpts_lidar1
    else:
        return False

    if save_result_path is not None:
        os.makedirs(os.path.dirname(save_result_path), exist_ok=True)
        make_matching_plot_with_numbers(deepcopy(ori_image), deepcopy(intensities_rgb_image), deepcopy(mkpts_camera), deepcopy(mkpts_lidar), save_result_path)  

    if len(mkpts_camera1) < threshold:
        return False
    else:
        return True
      

def gsplat_train(
    local_rank: int, 
    world_rank, 
    world_size: int, 
    cfg: Config, 
    render_dir: str, 
    render_poses: list,
    render_Ks: torch.Tensor,
    height: int,
    width: int,
    ):
    if world_size > 1 and not cfg.disable_viewer:
        cfg.disable_viewer = True
        if world_rank == 0:
            print("Viewer is disabled in distributed training.")

    runner = Runner(local_rank, world_rank, world_size, cfg)

    if cfg.ckpt is not None:
        # run eval only
        ckpts = [
            torch.load(file, map_location=runner.device, weights_only=True)
            for file in cfg.ckpt
        ]
        for k in runner.splats.keys():
            runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])

    runner.train()

    runner.render(
        render_dir=render_dir, 
        render_poses=render_poses,
        render_Ks=render_Ks,
        height=height,
        width=width,
        )


def main():
    # Config objects we can choose between.
    # Each is a tuple of (CLI description, config object).
    configs = {
        "default": (
            "Gaussian splatting training using densification heuristics from the original paper.",
            Config(
                strategy=DefaultStrategy(verbose=True),
            ),
        ),
        "mcmc": (
            "Gaussian splatting training using densification from the paper '3D Gaussian Splatting as Markov Chain Monte Carlo'.",
            Config(
                init_opa=0.5,
                init_scale=0.1,
                opacity_reg=0.01,
                scale_reg=0.01,
                strategy=MCMCStrategy(verbose=True),
            ),
        ),
    }
    cfg = tyro.extras.overridable_config_cli(configs)
    cfg.adjust_steps(cfg.steps_scaler)

    # Import BilateralGrid and related functions based on configuration
    if cfg.use_bilateral_grid or cfg.use_fused_bilagrid:
        if cfg.use_fused_bilagrid:
            cfg.use_bilateral_grid = True
            from fused_bilagrid import (
                BilateralGrid,
                color_correct,
                slice,
                total_variation_loss,
            )
        else:
            cfg.use_bilateral_grid = True
            from lib_bilagrid import (
                BilateralGrid,
                color_correct,
                slice,
                total_variation_loss,
            )

    # try import extra dependencies
    if cfg.compression == "png":
        try:
            import plas
            import torchpq
        except:
            raise ImportError(
                "To use PNG compression, you need to install "
                "torchpq (instruction at https://github.com/DeMoriarty/TorchPQ?tab=readme-ov-file#install) "
                "and plas (via 'pip install git+https://github.com/fraunhoferhhi/PLAS.git') "
            )

    if cfg.with_ut:
        assert cfg.with_eval3d, "Training with UT requires setting `with_eval3d` flag."

    result_dir = cfg.result_dir
    data_dir = os.path.join(cfg.data_dir, cfg.sequence_id)
    ########load lidar map#######
    world_points,intensity = generate_map(data_dir)
    intensity = intensity.reshape(-1)

    ########load lidar poses########
    poses_lidar_path = os.path.join(data_dir, 'lidar', 'poses.json')
    lidar_timestamps_path = os.path.join(data_dir, 'lidar', 'timestamps.json')

    with open(poses_lidar_path, 'r') as f:
        poses_lidar = json.load(f)
    with open(lidar_timestamps_path, 'r') as f:
        lidar_timestamps = json.load(f)

    camera_images_dir = os.path.join(data_dir, 'camera', cfg.camera_name)
    intrinsics_path = os.path.join(camera_images_dir, 'intrinsics.json')
    poses_camera2body_path = os.path.join(camera_images_dir, 'poses.json')
    camera_timestamps_path = os.path.join(camera_images_dir, 'timestamps.json')
    images_path = glob.glob(os.path.join(camera_images_dir,'*.jpg'))
    images_path = sorted(images_path, key=lambda x:int(os.path.basename(x)[:-4]))

    with open(intrinsics_path, 'r') as f:
        intrinsics = json.load(f)
    with open(poses_camera2body_path, 'r') as f:
        poses_camera2body = json.load(f)
    with open(camera_timestamps_path, 'r') as f:
        camera_timestamps = json.load(f)

    delta_T_fake = add_pose_perturbation_rpy(
        np.eye(4), 
        x=cfg.noise_x, 
        y=cfg.noise_y, 
        z=cfg.noise_z, 
        roll_deg=cfg.noise_roll, 
        pitch_deg=cfg.noise_pitch, 
        yaw_deg=cfg.noise_yaw,
    )
    delta_t_fake = cfg.noise_t

    inter_poses = render_inter_poses(
        intrinsics = intrinsics,
        world_points = world_points, 
        intensity = intensity,
        images_path = images_path, 
        camera_timestamps = camera_timestamps, 
        lidar_timestamps = lidar_timestamps, 
        poses_camera2body = poses_camera2body, 
        poses_lidar = poses_lidar, 
        render_inter_poses_image_dir = cfg.result_lidar_dir, 
        width = cfg.width, 
        height = cfg.height, 
        min_distance=0.1)
    inter_poses = [[t, Tb2w @ heading_position_to_mat(poses_camera2body[0]['heading'],poses_camera2body[0]['position']) ] for (t, Tb2w) in inter_poses]
    for epoch in range(cfg.epochs):
        cfg.result_dir = os.path.join(result_dir, str(epoch))

        opt_extrinsic(
            images_path = images_path,
            camera_timestamps = camera_timestamps,
            lidar_timestamps = lidar_timestamps,
            poses_lidar = poses_lidar,
            save_dir = os.path.join(cfg.result_dir, 'opt_calib'),
            world_points = world_points, 
            intensity = intensity,
            delta_T_fake = delta_T_fake,
            delta_t_fake = delta_t_fake,
            poses_camera2body = poses_camera2body,
            intrinsics = intrinsics,
            numsteps = cfg.numsteps,
            min_distance = 0.1,
        )
        cfg.delta_T_path = os.path.join(cfg.result_dir, 'opt_calib', 'delta_T_opt.npy')
        cfg.delta_t_path = os.path.join(cfg.result_dir, 'opt_calib', 'delta_t_opt.npy')
        os.makedirs(os.path.join(cfg.result_dir, 'render_images'), exist_ok=True)
        gsplat_train(
            local_rank = 0,
            world_rank = 0,
            world_size = 1,
            cfg = cfg,
            render_dir = os.path.join(cfg.result_dir, 'render_images'),
            render_poses = inter_poses,
            render_Ks = torch.tensor(
                [
                    [intrinsics['fx'], 0, intrinsics['cx']],
                    [0, intrinsics['fy'], intrinsics['cy']],
                    [0, 0, 1]
                ]
            ).unsqueeze(0),
            height = cfg.height,
            width = cfg.width,
        )
        
        for i in range(len(inter_poses)):
            render_lidar_image_path = os.path.join(cfg.result_lidar_dir, f'{i}.jpg')
            render_image_path = os.path.join(cfg.result_dir, 'render_images', f'{i}.png')

            if checker_image(render_image_path, render_lidar_image_path, threshold=10, save_result_path=os.path.join(cfg.result_dir, 'checker_render_images', f'{i}.png')):
                curr_camera_timestamp = inter_poses[i][0]

                for j in range(1, len(camera_timestamps)):
                    if camera_timestamps[i-1] < curr_camera_timestamp and curr_camera_timestamp < camera_timestamps[j]:
                        camera_timestamps.insert(j, curr_camera_timestamp)
                        images_path.insert(j, render_image_path)

if __name__ == "__main__":
    main()