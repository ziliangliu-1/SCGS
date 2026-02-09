import json
import os

# # 推荐的MKL优化设置
# os.environ.update({
#     'MKL_NUM_THREADS': '16',        # 根据你的CPU核心数调整
#     'OMP_NUM_THREADS': '16',
#     'MKL_DYNAMIC': 'FALSE',        # 禁用动态调整，获得稳定性能
#     'MKL_THREADING_LAYER': 'GNU'   # 使用GNU线程层
# })
# import mkl
# mkl.set_num_threads(16)
# print(f"✓ MKL线程数已设置为: {mkl.get_max_threads()}")

from typing import Any, Dict, List, Optional

import cv2
import glob
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
# from pycolmap import SceneManager
from tqdm import tqdm
from typing_extensions import assert_never
from collections import OrderedDict
from scipy.spatial.transform import Rotation as R
from copy import deepcopy
from pypcd4 import PointCloud
from scipy.linalg import logm, expm
from numpy.lib.recfunctions import structured_to_unstructured
import transforms3d as t3d
from numba import cuda,njit
import open3d as o3d

try:
    from .normalize import (
        align_principal_axes,
        similarity_from_cameras,
        transform_cameras,
        transform_points,
    )
except:
    print('warning: normalize not found')
    import sys
    sys.path.append('/workspace/lidar_3dgs/gsplat/examples/datasets')
    from normalize import (
        align_principal_axes,
        similarity_from_cameras,
        transform_cameras,
        transform_points,
    )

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

def _get_rel_paths(path_dir: str) -> List[str]:
    """Recursively get relative paths of files in a directory."""
    paths = []
    for dp, dn, fn in os.walk(path_dir):
        for f in fn:
            paths.append(os.path.relpath(os.path.join(dp, f), path_dir))
    return paths

def get_point_indices(points_camera, camera:Camera):

    @njit
    def generate_depth(points_camera, depth_image, u_v, point_indices, image_width, image_height):
        for id,(x,y,z) in enumerate(points_camera):
            u,v,_ = u_v[id]
            if z < 0.1:
                continue
            if not ((u >= 0) & (u < image_width) & (v >= 0) & (v < image_height)):
                continue
            if z < depth_image[v, u]:
                depth_image[v, u] = z
                point_indices[v, u] = id
        
        return depth_image,point_indices

    u_v = camera.camera2image(points_camera)
    u_v = np.round(u_v).astype(int)
    image_height=camera.height
    image_width=camera.width

    point_indices = np.full((image_height, image_width), np.finfo(np.float32).max, dtype=np.float32)
    depth_image = np.full((image_height, image_width), np.finfo(np.float32).max, dtype=np.float32)
    depth_image,point_indices = generate_depth(points_camera, depth_image, u_v, point_indices, image_width, image_height)

    max_val_mask = point_indices != np.finfo(np.float32).max
    point_indices = point_indices[max_val_mask]
    depth_image[~max_val_mask] = 0

    return depth_image, point_indices.astype(int)

def downsample_pc(p_lidar, intensity=None, downsample=0.01):
    if downsample > 0:
        grid_indices = np.floor(p_lidar / downsample).astype(int)
        grid_dict = {}
        for i, idx in enumerate(grid_indices):
            key = tuple(idx)
            if key not in grid_dict:
                grid_dict[key] = i
        selected_indices = list(grid_dict.values())
        p_lidar = p_lidar[selected_indices]
        if intensity is not None:
            intensity = intensity[selected_indices]
    return p_lidar, intensity

class Hilti_Parser_opt:
    def __init__(
        self,
        file_path: str = '/share/ziliang.liu/3dgs_data/nuscence/data',
        sequece_id: str = '001',
        camera_name: str = 'CAM_FRONT',
        normalize: bool = False,
        test_every: int = 8,
        factor: int = 1,
        delta_T_path: str = None,
        delta_t_path: str = None,
    ) -> None:
        self.file_path = os.path.join(file_path, sequece_id)
        self.test_every = test_every
        self.normalize = normalize
        self.factor = factor

        root_image_dir = os.path.join(self.file_path, 'camera', camera_name)
        self.image_paths = glob.glob(os.path.join(root_image_dir,'*.jpg'))
        self.image_paths = sorted(self.image_paths, key=lambda x:int(x.split('/')[-1].split('.')[0]))
        root_lidar_dir = os.path.join(self.file_path, 'lidar')
        lidar_paths = glob.glob(os.path.join(root_lidar_dir,'*.pcd'))
        lidar_paths = sorted(lidar_paths, key=lambda x:int(x.split('/')[-1].split('.')[0]))

        image_h, image_w, _ = cv2.imread(self.image_paths[0]).shape
        camera_timestamps_path = os.path.join(root_image_dir, 'timestamps.json')
        poses_camera2body_path = os.path.join(root_image_dir, 'poses.json')
        lidar_timestamps_path = os.path.join(root_lidar_dir, 'timestamps.json')
        
        # load meta data
        with open(poses_camera2body_path, 'r') as f:
            poses_camera2body = json.load(f)
        with open(camera_timestamps_path, 'r') as f:
            camera_timestamps = json.load(f)
        # with open(os.path.join(root_image_dir, 'lidar_timestamps.json'), 'r') as f:
        #     cam2lidar_time = json.load(f)
        with open(lidar_timestamps_path, 'r') as f:
            lidar_timestamps = json.load(f)

        poses_path = os.path.join(root_lidar_dir, 'poses.json')
        with open(poses_path,'r') as f:
            all_q_poses = json.load(f)

        lidar_time_path = {}
        for idx, lidar_timestamp in enumerate(lidar_timestamps):
            lidar_time_path[lidar_timestamp] = lidar_paths[idx]

        lidar_pose = {}
        for idx, lidar_timestamp in enumerate(lidar_timestamps):
            lidar_pose[lidar_timestamp] = all_q_poses[idx]
        
        with open(os.path.join(root_image_dir,'intrinsics.json'), 'r') as f:
            intrinsics = json.load(f)
        K = np.array([
            [intrinsics['fx'],  0.0,                intrinsics['cx']],
            [0.0,               intrinsics['fy'],   intrinsics['cy']],
            [0.0,               0.0,                1.0]
        ])
        K[:2, :] /= factor
        # with open(os.path.join(root_image_dir,'all_ego_poses.json'), 'r') as f:
        #     all_ego_pose = json.load(f)

        delta_T = np.eye(4)
        delta_t = 0
        T_w2b_list = self.load_opt_w2b(camera_timestamps, lidar_timestamps, all_q_poses, delta_T, delta_t)

        w2c_mats = []
        camera_ids = []
        Ks_dict = dict()
        params_dict = dict()
        imsize_dict = dict()  # width, height
        mask_dict = dict()

        for idx in range(len(self.image_paths)):
            camera_timestamp = camera_timestamps[idx]

            T_w2b = T_w2b_list[idx]
            if T_w2b is None:
                print(f'camera_timestamp: {camera_timestamp} has no T_w2b')
                raise ValueError(f'camera_timestamp: {camera_timestamp} has no T_w2b')
            else:
                T_b2w = np.linalg.inv(T_w2b)

            c2v = poses_camera2body[idx]
            T_c2b = self.heading_position_to_mat(c2v['heading'],c2v['position'])
            T_c2w = T_b2w @ T_c2b

            w2c_mats.append(np.linalg.inv(T_c2w))
            camera_ids.append(idx)
            Ks_dict[idx] = K.copy()
            params = np.empty(0, dtype=np.float32)
            camtype = "perspective"
            params_dict[idx] = params
            imsize_dict[idx] = (image_w // factor, image_h // factor)
            mask_dict[idx] = None

        w2c_mats = np.stack(w2c_mats, axis=0)
        camtoworlds = np.linalg.inv(w2c_mats)

        # Load extended metadata. Used by Bilarf dataset.
        self.extconf = {
            "spiral_radius_scale": 1.0,
            "no_factor_suffix": False,
        }

        points_w = []
        for idx in range(len(self.image_paths)):
            camera_timestamp = camera_timestamps[idx]
            # lidar_timestamp = cam2lidar_time[str(camera_timestamp)]
            before_time, after_time, id_before, id_after = self._get_lidar_time_id(lidar_timestamps, camera_timestamp)
            if abs(before_time - camera_timestamp) < abs(camera_timestamp - after_time):
                lidar_timestamp = lidar_timestamps[id_before]
            else:
                lidar_timestamp = lidar_timestamps[id_after]

            lidar_path = lidar_time_path[lidar_timestamp]

            pc = PointCloud.from_path(lidar_path)
            p_lidar = structured_to_unstructured(pc.pc_data[['x', 'y', 'z']])

            distance = np.sqrt(np.sum(p_lidar**2, axis=1))
            filter_mask = distance > 3.2
            p_lidar = p_lidar[filter_mask]

            curr_pose = lidar_pose[lidar_timestamp]
            lidar_to_vehicle = curr_pose['lidar_to_vehicle']
            vehicle_to_world = curr_pose['vehicle_to_world']

            T_lidar_to_vehicle = self.heading_position_to_mat(lidar_to_vehicle['heading'],lidar_to_vehicle['position'])
            T_vehicle_to_world = self.heading_position_to_mat(vehicle_to_world['heading'],vehicle_to_world['position'])
            T_lidar_to_world = T_vehicle_to_world @ T_lidar_to_vehicle

            p_w = (T_lidar_to_world[:3,:3] @ p_lidar.T + T_lidar_to_world[:3,3:]).T
            points_w.append(p_w)

        points_w = np.concatenate(points_w, axis=0)
        points_w, _ = downsample_pc(points_w, downsample=0.01)

        point_indices = dict()
        for idx in tqdm(range(len(self.image_paths)),desc='get point_indices:'):
            curr_T_c2w = camtoworlds[idx]
            curr_T_w2c = np.linalg.inv(curr_T_c2w)
            points_camera = (curr_T_w2c[:3,:3] @ points_w.T + curr_T_w2c[:3,3:]).T
            curr_Camera = Camera(width=imsize_dict[idx][0],height=imsize_dict[idx][1],K=Ks_dict[idx].copy())
            _, curr_point_indices = get_point_indices(points_camera, curr_Camera,)
            point_indices[idx] = curr_point_indices
        
        self.point_indices = point_indices

        camtoworlds = np.array(camtoworlds) # (n,4,4)

        # Normalize the world space.
        if self.normalize:
            T1 = similarity_from_cameras(camtoworlds)
            camtoworlds = transform_cameras(T1, camtoworlds)
            points_w = transform_points(T1, points_w)

            T2 = align_principal_axes(points_w)
            camtoworlds = transform_cameras(T2, camtoworlds)
            points_w = transform_points(T2, points_w)

            transform = T2 @ T1

            # Fix for up side down. We assume more points towards
            # the bottom of the scene which is true when ground floor is
            # present in the images.
            if np.median(points_w[:, 2]) > np.mean(points_w[:, 2]):
                # rotate 180 degrees around x axis such that z is flipped
                T3 = np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
                camtoworlds = transform_cameras(T3, camtoworlds)
                points_w = transform_points(T3, points_w)
                transform = T3 @ transform
        else:
            transform = np.eye(4)

        self.camtoworlds = camtoworlds  # np.ndarray, (num_images, 4, 4)
        self.camera_ids = camera_ids  # List[int], (num_images,)
        self.Ks_dict = Ks_dict  # Dict of camera_id -> K
        self.params_dict = params_dict  # Dict of camera_id -> params
        self.imsize_dict = imsize_dict  # Dict of camera_id -> (width, height)
        self.mask_dict = mask_dict  # Dict of camera_id -> mask
        self.points = points_w  # np.ndarray, (num_points, 3)
        self.point_indices = point_indices  # Dict[str, np.ndarray], image_name -> [M,]
        self.transform = transform  # np.ndarray, (4, 4)

        # undistortion
        self.mapx_dict = dict()
        self.mapy_dict = dict()
        self.roi_undist_dict = dict()
        for camera_id in self.params_dict.keys():
            params = self.params_dict[camera_id]
            if len(params) == 0:
                continue  # no distortion
            assert camera_id in self.Ks_dict, f"Missing K for camera {camera_id}"
            assert (
                camera_id in self.params_dict
            ), f"Missing params for camera {camera_id}"
            K = self.Ks_dict[camera_id]
            width, height = self.imsize_dict[camera_id]

            if camtype == "perspective":
                K_undist, roi_undist = cv2.getOptimalNewCameraMatrix(
                    K, params, (width, height), 0
                )
                mapx, mapy = cv2.initUndistortRectifyMap(
                    K, params, None, K_undist, (width, height), cv2.CV_32FC1
                )
                mask = None
            else:
                raise ValueError(f"Unknown camtype {camtype}")

            self.mapx_dict[camera_id] = mapx
            self.mapy_dict[camera_id] = mapy
            self.Ks_dict[camera_id] = K_undist
            self.roi_undist_dict[camera_id] = roi_undist
            self.imsize_dict[camera_id] = (roi_undist[2], roi_undist[3])
            self.mask_dict[camera_id] = mask

        # size of the scene measured by cameras
        camera_locations = camtoworlds[:, :3, 3]
        scene_center = np.mean(camera_locations, axis=0)
        dists = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale = np.max(dists)

    def heading_position_to_mat(self, heading, position):
        quat = np.array([heading["w"], heading["x"], heading["y"], heading["z"]])
        pos = np.array([position["x"], position["y"], position["z"]])
        transform_matrix = t3d.affines.compose(np.array(pos),
                                            t3d.quaternions.quat2mat(quat),
                                            [1.0, 1.0, 1.0])
        return transform_matrix
    
    def _get_lidar_time_id(self, lidar_timestamps:list[int], target_time:int):
        for id in range(0,len(lidar_timestamps)-1):
            before_time = lidar_timestamps[id]
            after_time = lidar_timestamps[id + 1]
            if before_time <= target_time and target_time <= after_time:
                return before_time, after_time, id, id+1
            
        return None,None,None,None

    def pose_interpolation_with_gradient(self, T1, T2, t1, t2, t):
        """
        位姿插值及梯度计算
        
        Args:
            T1, T2: 4x4 位姿矩阵
            t1, t2: 对应时间戳
            t: 目标时间戳
        
        Returns:
            T: 插值位姿
            dT_dt: 位姿对时间的梯度
        """
        def se3_matrix_to_vector(xi_matrix):
            """将4×4的李代数矩阵转换为6×1的twist向量"""
            # 提取旋转部分（反对称矩阵）
            omega_hat = xi_matrix[:3, :3]
            # 提取平移部分
            v = xi_matrix[:3, 3]
            
            # 从反对称矩阵提取旋转向量
            omega = np.array([omega_hat[2,1], omega_hat[0,2], omega_hat[1,0]])
            
            # 组合成twist向量 [v; omega]
            twist = np.concatenate([v, omega])
            return twist.reshape(6, 1)
        # 归一化插值参数
        alpha = (t - t1) / (t2 - t1)
        
        # 计算李代数元素
        xi = logm(np.linalg.inv(T1) @ T2)
        
        # 插值位姿
        T = T1 @ expm(alpha * xi)
        
        # 梯度计算
        dT_dalpha = se3_matrix_to_vector(xi)
        dalpha_dt = 1.0 / (t2 - t1)
        dT_dt = dT_dalpha * dalpha_dt
        
        return T, dT_dt
    
    def load_opt_w2b(self, camera_timestamps, lidar_timestamps, poses_lidar, delta_T, delta_t):
        T_w2b_list = []
        for id in range(len(self.image_paths)):
            camera_timestamp = camera_timestamps[id]
            before_time, after_time, before_id, after_id = self._get_lidar_time_id(lidar_timestamps, camera_timestamp)
            if before_time is None:
                T_w2b_list.append(None)
                continue

            vehicle_to_world_before = poses_lidar[before_id]['vehicle_to_world']
            T_vehicle_to_world_before = self.heading_position_to_mat(vehicle_to_world_before['heading'],vehicle_to_world_before['position'])
            vehicle_to_world_after = poses_lidar[after_id]['vehicle_to_world']
            T_vehicle_to_world_after = self.heading_position_to_mat(vehicle_to_world_after['heading'],vehicle_to_world_after['position'])
            T_w2b_before = np.linalg.inv(T_vehicle_to_world_before)
            T_w2b_after = np.linalg.inv(T_vehicle_to_world_after)

            T_w2b_withfakedeltat, _ = self.pose_interpolation_with_gradient(T_w2b_before,T_w2b_after,before_time,after_time,camera_timestamp + delta_t)
            T_w2b_fake = delta_T @ T_w2b_withfakedeltat

            T_w2b_list.append(T_w2b_fake)
        
        return T_w2b_list


class Hilti_Dataset_opt:
    def __init__(
        self,
        parser: Hilti_Parser_opt,
        split: str = "train",
        patch_size: Optional[int] = None,
        load_depths: bool = False,
    ):
        self.parser = parser
        self.split = split
        self.patch_size = patch_size
        self.load_depths = load_depths
        indices = np.arange(len(self.parser.image_paths))
        if split == "train":
            self.indices = indices[indices % self.parser.test_every != 0]
        else:
            self.indices = indices[indices % self.parser.test_every == 0]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        index = self.indices[item]
        image = imageio.imread(self.parser.image_paths[index])[..., :3]
        image = np.array(
            Image.fromarray(image).resize(self.parser.imsize_dict[index], Image.BICUBIC)
        )
        K = self.parser.Ks_dict[index].copy()
        params = self.parser.params_dict[index]
        camtoworlds = self.parser.camtoworlds[index]
        mask = self.parser.mask_dict[index]

        if len(params) > 0:
            # Images are distorted. Undistort them.
            mapx, mapy = (
                self.parser.mapx_dict[index],
                self.parser.mapy_dict[index],
            )
            image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
            x, y, w, h = self.parser.roi_undist_dict[index]
            image = image[y : y + h, x : x + w]

        if self.patch_size is not None:
            # Random crop.
            h, w = image.shape[:2]
            x = np.random.randint(0, max(w - self.patch_size, 1))
            y = np.random.randint(0, max(h - self.patch_size, 1))
            image = image[y : y + self.patch_size, x : x + self.patch_size]
            K[0, 2] -= x
            K[1, 2] -= y

        data = {
            "K": torch.from_numpy(K).float(),
            "camtoworld": torch.from_numpy(camtoworlds).float(),
            "image": torch.from_numpy(image).float(),
            "image_id": item,  # the index of the image in the dataset
        }
        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()

        if self.load_depths:
            # projected points to image plane to get depths
            worldtocams = np.linalg.inv(camtoworlds)
            point_indices = self.parser.point_indices[index]
            points_world = self.parser.points[point_indices]
            points_cam = (worldtocams[:3, :3] @ points_world.T + worldtocams[:3, 3:4]).T
            points_proj = (K @ points_cam.T).T
            points = points_proj[:, :2] / points_proj[:, 2:3]  # (M, 2)
            depths = points_cam[:, 2]  # (M,)
            # filter out points outside the image
            selector = (
                (points[:, 0] >= 0)
                & (points[:, 0] < image.shape[1])
                & (points[:, 1] >= 0)
                & (points[:, 1] < image.shape[0])
                & (depths > 0)
            )
            points = points[selector]
            depths = depths[selector]
            data["points"] = torch.from_numpy(points).float()
            data["depths"] = torch.from_numpy(depths).float()

        return data
    

if __name__ == "__main__":
    import imageio.v2 as imageio
    import open3d as o3d

    # Parse COLMAP data.
    parser = Hilti_Parser_opt(
        file_path = '/workspace/depth_expriments/data_process/lidar2camera/temp/hilti_pandaset',
        sequece_id = 'site3_handheld_4',
        factor = 2, 
        # delta_T_path = '/workspace/depth_expriments/data_process/lidar2camera/temp/results/000/delta_T_opt.npy',
        # delta_t_path = '/workspace/depth_expriments/data_process/lidar2camera/temp/results/000/t_opt.npy',
    )

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(parser.points)
    o3d.io.write_point_cloud("output.pcd", pcd)

    dataset = Hilti_Dataset_opt(parser, split="train", load_depths=True)
    print(f"Dataset: {len(dataset)} images.")

    writer = imageio.get_writer("./points_pandaset.mp4", fps=10)
    for data in tqdm(dataset, desc="Plotting points"):
        image = data["image"].numpy().astype(np.uint8)
        points = data["points"].numpy()
        depths = data["depths"].numpy()
        for x, y in points:
            cv2.circle(image, (int(x), int(y)), 2, (255, 0, 0), -1)
        writer.append_data(image)
    writer.close()
