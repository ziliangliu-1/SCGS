import json
import os

# 推荐的MKL优化设置
os.environ.update({
    'MKL_NUM_THREADS': '24',        # 根据你的CPU核心数调整
    'OMP_NUM_THREADS': '24',
    'MKL_DYNAMIC': 'FALSE',        # 禁用动态调整，获得稳定性能
    'MKL_THREADING_LAYER': 'GNU'   # 使用GNU线程层
})
import mkl
mkl.set_num_threads(24)
print(f"✓ MKL线程数已设置为: {mkl.get_max_threads()}")

from typing import Any, Dict, List, Optional

import cv2
import glob
import imageio.v2 as imageio
import numpy as np
import torch
import open3d as o3d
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

from pandaset import DataSet,geometry

try:
    from .normalize import (
        align_principal_axes,
        similarity_from_cameras,
        transform_cameras,
        transform_points,
    )
except:
    import sys
    sys.path.append('/share/ziliang.liu/workspace/gsplat/examples/datasets')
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


def get_point_indices(points_camera, camera:Camera, device='cpu'):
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

class Pandaset_Parser:
    def __init__(
        self,
        file_path: str = '/share/ziliang.liu/3dgs_data/pandaset',
        sequece_id: str = '001',
        camera_name: str = 'front_camera',
        normalize: bool = False,
        test_every: int = 8,
    ) -> None:
        self.file_path = os.path.join(file_path, sequece_id)
        self.test_every = test_every
        self.normalize = normalize

        root_image_path = os.path.join(self.file_path, 'camera', camera_name)
        self.image_paths = glob.glob(os.path.join(root_image_path,'*.jpg'))
        self.image_paths = sorted(self.image_paths, key=lambda x:int(x.split('/')[-1].split('.')[0]))
        self.image_h, self.image_w, _ = cv2.imread(self.image_paths[0]).shape

        with open(os.path.join(root_image_path,'intrinsics.json'), 'r') as f:
            intrinsics = json.load(f)
        self.K = np.array([
            [intrinsics['fx'],  0.0,                intrinsics['cx']],
            [0.0,               intrinsics['fy'],   intrinsics['cy']],
            [0.0,               0.0,                1.0]
        ])

        points, T_b2w_list, T_c2w_list = self.generate_map(file_path,camera_name,sequece_id)

        noisy_delta_T = np.eye(4)
        noisy_delta_T = np.array(
            [[ 0.99994753 ,-0.00313126 ,-0.00975336 ,-0.09469281],
            [ 0.00311581 , 0.99999387, -0.00159915 ,-0.06023247],
            [ 0.00975831 , 0.00156868 , 0.99995116 , 0.02997689],
            [ 0.        ,  0.         , 0.        ,  1.        ]]
            )
        opt_delta_T = np.eye(4)
        # opt_delta_T = np.array(
        #     [[ 9.99932141e-01, -5.77752385e-04 , 1.16352859e-02, -1.07353921e-01],
        #     [ 7.78895678e-04,  9.99850209e-01 ,-1.72902478e-02 , 1.45127203e-01],
        #     [-1.16235537e-02 , 1.72981373e-02 , 9.99782810e-01  ,3.14362038e-02],
        #     [ 0.00000000e+00 , 0.00000000e+00 , 0.00000000e+00 , 1.00000000e+00]]
        # )
        print(opt_delta_T @ noisy_delta_T)

        self.camtoworlds = []
        for seq_idx in range(len(self.image_paths)):
            curr_T_b2w = self.heading_position_to_mat(T_b2w_list[seq_idx]['heading'],T_b2w_list[seq_idx]['position'])
            curr_T_w2b = np.linalg.inv(curr_T_b2w)
            curr_T_c2w = self.heading_position_to_mat(T_c2w_list[seq_idx]['heading'],T_c2w_list[seq_idx]['position'])

            curr_T_w2b_withfakedeltaTt = opt_delta_T @ noisy_delta_T @ curr_T_w2b

            curr_Tb2c = np.linalg.inv(curr_T_c2w) @ curr_T_b2w
            curr_T_w2c = curr_Tb2c @ curr_T_w2b_withfakedeltaTt
            self.camtoworlds.append(np.linalg.inv(curr_T_w2c))
        
        self.camtoworlds = np.array(self.camtoworlds) # (n,4,4)

        point_indices = dict()
        for id in tqdm(range(len(self.image_paths)),desc='get point_indices:'):
        # for id in tqdm(range(20),desc='get point_indices:'):
            curr_T_c2w = self.camtoworlds[id]
            curr_T_w2c = np.linalg.inv(curr_T_c2w)
            points_camera = (curr_T_w2c[:3,:3] @ points.T + curr_T_w2c[:3,3:]).T
            curr_Camera = Camera(width=self.image_w,height=self.image_h,K=self.K.copy())
            _, curr_point_indices = get_point_indices(points_camera, curr_Camera, points.copy())
            point_indices[id] = curr_point_indices

        self.point_indices = point_indices

        # Normalize the world space.
        if self.normalize:
            T1 = similarity_from_cameras(camtoworlds)
            camtoworlds = transform_cameras(T1, camtoworlds)
            points = transform_points(T1, points)

            T2 = align_principal_axes(points)
            camtoworlds = transform_cameras(T2, camtoworlds)
            points = transform_points(T2, points)

            transform = T2 @ T1

            # Fix for up side down. We assume more points towards
            # the bottom of the scene which is true when ground floor is
            # present in the images.
            if np.median(points[:, 2]) > np.mean(points[:, 2]):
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
                points = transform_points(T3, points)
                transform = T3 @ transform
        else:
            transform = np.eye(4)

        self.transform = transform
        self.points = points
        self.points_rgb = np.full((points.shape[0], points.shape[1]), 125, dtype=np.float32)

        # size of the scene measured by cameras
        camera_locations = self.camtoworlds[:, :3, 3]
        scene_center = np.mean(camera_locations, axis=0)
        dists = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale = np.max(dists)

    def _get_lidar_time_id(self, lidar_timestamps:list[int], target_time:int):
        for id in range(0,len(lidar_timestamps)-1):
            before_time = lidar_timestamps[id]
            after_time = lidar_timestamps[id + 1]
            if before_time <= target_time and target_time <= after_time:
                return before_time, after_time, id, id+1
            
        return None,None,None,None

    def heading_position_to_mat(self, heading, position):
        quat = np.array([heading["w"], heading["x"], heading["y"], heading["z"]])
        pos = np.array([position["x"], position["y"], position["z"]])
        transform_matrix = t3d.affines.compose(np.array(pos),
                                            t3d.quaternions.quat2mat(quat),
                                            [1.0, 1.0, 1.0])
        return transform_matrix

    def generate_map(self, root_file_path:str, camera_name, seq_idx:str):
        def create_obb_from_8_points_method1(corners):
            """
            方法1：使用create_from_points创建OBB
            这会计算最小包围盒，可能与原始OBB略有不同
            """
            # 将8个角点转换为Open3D点云
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(corners)
            
            # 创建OrientedBoundingBox
            obb = pcd.get_oriented_bounding_box()
            
            return obb

        def generate_curr_map(
            seq_idx:int,
            lidar_data,
            frame_nums:int,
            cuboids,
        ):
            """
            return:
                total_lidar_xyz:(n,3)
                total_lidar_intensity:(n,)
            """
            # TODO:去掉动态物体
            before_idx = max(0,seq_idx-frame_nums)
            after_idx = min(len(lidar_data),seq_idx+frame_nums)

            curr_frame_id = seq_idx - before_idx

            all_lidar_data = lidar_data[before_idx:after_idx + 1]

            total_lidar_xyz = []
            total_lidar_intensity = []
            for frame_id,curr_lidar in enumerate(all_lidar_data):
                points3d_lidar_xyz = curr_lidar.to_numpy()[:, :3]
                points3d_lidar_intensity = curr_lidar.to_numpy()[:, 3]
                mask = points3d_lidar_intensity!=0
                points3d_lidar_xyz = points3d_lidar_xyz[mask]
                points3d_lidar_intensity = points3d_lidar_intensity[mask]

                if frame_id != curr_frame_id:
                    curr_all_dynamic_bboxes = []
                    curr_bboxes = cuboids[frame_id]
                    for bbox_id in range(len(curr_bboxes)):
                        curr_bbox = curr_bboxes.iloc[bbox_id]
                        if curr_bbox['stationary'] or curr_bbox['cuboids.sensor_id'] == 1:
                            continue
                        yaw = curr_bbox['yaw']
                        position_x = curr_bbox['position.x']
                        position_y = curr_bbox['position.y']
                        position_z = curr_bbox['position.z']
                        dimensions_x = curr_bbox['dimensions.x']
                        dimensions_y = curr_bbox['dimensions.y']
                        dimensions_z = curr_bbox['dimensions.z']

                        obb = create_obb_from_8_points_method1(geometry.center_box_to_corners((position_x, position_y, position_z, dimensions_x, dimensions_y, dimensions_z, yaw)))
                        curr_all_dynamic_bboxes.append(obb)

                    curr_pcd = o3d.geometry.PointCloud()
                    curr_pcd.points = o3d.utility.Vector3dVector(points3d_lidar_xyz)

                    n_points = len(points3d_lidar_xyz)
                    inside_any_box = np.zeros(n_points, dtype=bool)
                    # box_assignment = np.full(n_points, -1, dtype=int)

                    for box_idx, bbox in enumerate(curr_all_dynamic_bboxes):
                        # 获取框内点的索引
                        inside_indices = bbox.get_point_indices_within_bounding_box(curr_pcd.points)
                        inside_any_box[inside_indices] = True
                    
                    # 获取框外的点
                    # outside_indices = np.where(~inside_any_box)[0]
                    # removed_indices = np.where(inside_any_box)[0]
                    points3d_lidar_xyz = points3d_lidar_xyz[~inside_any_box]
                    points3d_lidar_intensity = points3d_lidar_intensity[~inside_any_box]

                total_lidar_xyz.append(points3d_lidar_xyz)
                total_lidar_intensity.append(points3d_lidar_intensity.reshape(-1,1))

            total_lidar_xyz = np.vstack(total_lidar_xyz)
            total_lidar_intensity = np.vstack(total_lidar_intensity)
            total_lidar_intensity = total_lidar_intensity[:,0]

            return total_lidar_xyz,total_lidar_intensity

        dataset = DataSet(root_file_path)
        sequence = dataset[seq_idx]
        sequence.load()

        sequence.lidar.set_sensor(0)
        T_b2w_list = sequence.lidar.poses
        T_c2w_list = sequence.camera[camera_name].poses

        sequence.lidar.set_sensor(0)
        lidar_data = sequence.lidar
        choosen_camera = sequence.camera[camera_name]
        cuboids = sequence.cuboids

        lidar_xyz, lidar_intensity = generate_curr_map(40,sequence.lidar[:],100,cuboids)
        dataset.unload(seq_idx)

        return lidar_xyz, T_b2w_list, T_c2w_list


class Pandaset_Dataset:
    def __init__(
        self,
        parser: Pandaset_Parser,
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
        K = self.parser.K.copy()
        camtoworlds = self.parser.camtoworlds[index]
        mask = None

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
            # TODO:load world points
            # lidar_path = self.parser.all_lidar_path[index]
            # pc = PointCloud.from_path(lidar_path)
            # p_lidar = structured_to_unstructured(pc.pc_data[['x', 'y', 'z']])
            # points_world = self.parser.all_T_lidar2word[]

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
    import argparse

    import imageio.v2 as imageio

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/360_v2/garden")
    parser.add_argument("--factor", type=int, default=4)
    args = parser.parse_args()

    # Parse COLMAP data.
    parser = Pandaset_Parser(
        # data_dir=args.data_dir, factor=args.factor, normalize=True, test_every=8
    )
    dataset = Pandaset_Dataset(parser, split="train", load_depths=True)
    print(f"Dataset: {len(dataset)} images.")

    writer = imageio.get_writer("/share/ziliang.liu/workspace/gsplat/examples/results/points_pandaset.mp4", fps=30)
    for data in tqdm(dataset, desc="Plotting points"):
        image = data["image"].numpy().astype(np.uint8)
        points = data["points"].numpy()
        depths = data["depths"].numpy()
        for x, y in points:
            cv2.circle(image, (int(x), int(y)), 2, (255, 0, 0), -1)
        writer.append_data(image)
    writer.close()
