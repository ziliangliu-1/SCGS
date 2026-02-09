import matplotlib.pyplot as plt
import os
import argparse
from nuscenes.nuscenes import NuScenes
import shutil
import numpy as np
import json
from scipy.spatial.transform import Rotation as R
from pyquaternion import Quaternion
from pypcd4 import PointCloud
from collections import defaultdict,OrderedDict
from copy import deepcopy

from tqdm import tqdm


def save_all_camera_data(
        nusc,
        curr_scene,
        root_save_path = '/workspace/lidar_camera_match/temp/test_output/000/camera',
        only_key_frame=False,
        tqdm_position=None):
    def get_camera_intrinsics_external(nusc, sample_token, camera_channel):
        """获取相机内参"""
        sample = nusc.get('sample', sample_token)
        camera_token = sample['data'][camera_channel]
        camera_data = nusc.get('sample_data', camera_token)
        
        calibrated_sensor_token = camera_data['calibrated_sensor_token']
        calibrated_sensor = nusc.get('calibrated_sensor', calibrated_sensor_token)
        
        camera_intrinsic = np.array(calibrated_sensor['camera_intrinsic'])
        camera_external = {
            "position": {
                "x": calibrated_sensor['translation'][0],
                "y": calibrated_sensor['translation'][1],
                "z": calibrated_sensor['translation'][2]
            },
            "heading": {
                "w": calibrated_sensor['rotation'][0],
                "x": calibrated_sensor['rotation'][1],
                "y": calibrated_sensor['rotation'][2],
                "z": calibrated_sensor['rotation'][3],
            }
        }
        
        return camera_intrinsic,camera_external

    camera_channels = [
        'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
        'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
    ]
    camera_metas = {
        'CAM_FRONT':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}}, 
        'CAM_FRONT_LEFT':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}}, 
        'CAM_FRONT_RIGHT':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}},
        'CAM_BACK':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}}, 
        'CAM_BACK_LEFT':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}}, 
        'CAM_BACK_RIGHT':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}},
    }

    with tqdm(desc=f"Processing {curr_scene['name']}", position=tqdm_position, leave=False) as pbar:
        for camera_channel in camera_channels:
            # print(f"Processing {camera_channel}...")
            
            sample_dir = os.path.join(root_save_path, camera_channel)
            os.makedirs(sample_dir, exist_ok=True)
            
            first_sample_token = curr_scene['first_sample_token']
            first_sample = nusc.get('sample', first_sample_token)
            first_camera_token = first_sample['data'][camera_channel]
            
            current_camera_token = first_camera_token
            frame_id = 0

            while current_camera_token:
                camera_data = nusc.get('sample_data', current_camera_token)
                
                sample_token = camera_data['sample_token']
                sample = nusc.get('sample', sample_token)
                if sample['scene_token'] != curr_scene['token']:
                    break
                
                if only_key_frame and not camera_data['is_key_frame']:
                    current_camera_token = camera_data['next']
                    continue

                ego_pose = {
                    'position':{
                        'x': nusc.get('ego_pose',sample['data'][camera_channel])['translation'][0],
                        'y': nusc.get('ego_pose',sample['data'][camera_channel])['translation'][1],
                        'z': nusc.get('ego_pose',sample['data'][camera_channel])['translation'][2],
                    },
                    'heading':{
                        'w': nusc.get('ego_pose',sample['data'][camera_channel])['rotation'][0],
                        'x': nusc.get('ego_pose',sample['data'][camera_channel])['rotation'][1],
                        'y': nusc.get('ego_pose',sample['data'][camera_channel])['rotation'][2],
                        'z': nusc.get('ego_pose',sample['data'][camera_channel])['rotation'][3],
                    }
                }
                timestamps = camera_data['timestamp']

                lidar_token = sample['data']['LIDAR_TOP'] 
                lidar_data = nusc.get('sample_data', lidar_token)
                lidar_timestamp = lidar_data['timestamp']
                camera_metas[camera_channel]['lidar_timestamps'][timestamps] = lidar_timestamp   

                intrinsics, T_c2b = get_camera_intrinsics_external(nusc, sample_token, camera_channel)
                camera_metas[camera_channel]['timestamps'].append(timestamps)
                camera_metas[camera_channel]['poses'].append(T_c2b)
                camera_metas[camera_channel]['intrinsics'] = {
                    'fx': intrinsics[0,0],
                    'fy': intrinsics[1,1],
                    'cx': intrinsics[0,2],
                    'cy': intrinsics[1,2]
                }
                if camera_data['is_key_frame']:
                    assert nusc.get('ego_pose',sample['data'][camera_channel])['timestamp'] == timestamps
                    camera_metas[camera_channel]['ego_poses'][timestamps] = ego_pose
                camera_metas[camera_channel]['all_poses'][timestamps] = ego_pose

                src_path = os.path.join(nusc.dataroot, camera_data['filename'])
                dst_path = os.path.join(sample_dir, f"{frame_id:06d}.jpg")
                shutil.copy2(src_path, dst_path)
                
                # print(f"  Saved frame {frame_id}: {camera_data['filename']}")
                pbar.update(1)
                pbar.set_postfix(frame=frame_id,channel=camera_channel)
                
                current_camera_token = camera_data['next']
                frame_id += 1
            
            # print(f"Finished {camera_channel}: {frame_id} frames")

        for camera_channel in camera_channels:
            json_times_path = os.path.join(root_save_path,camera_channel,'timestamps.json')
            json_poses_path = os.path.join(root_save_path,camera_channel,'poses.json')
            json_intrinsics = os.path.join(root_save_path,camera_channel,'intrinsics.json')
            json_ego_poses_path = os.path.join(root_save_path,camera_channel,'ego_poses.json')
            json_all_poses_path = os.path.join(root_save_path,camera_channel,'all_ego_poses.json')
            json_lidar_timestamps_path = os.path.join(root_save_path,camera_channel,'lidar_timestamps.json')
            with open(json_times_path, 'w') as f:
                json.dump(camera_metas[camera_channel]['timestamps'],f,indent=4)
            with open(json_poses_path, 'w') as f:
                json.dump(camera_metas[camera_channel]['poses'],f,indent=4)
            with open(json_intrinsics, 'w') as f:
                json.dump(camera_metas[camera_channel]['intrinsics'],f,indent=4)
            with open(json_ego_poses_path, 'w') as f:
                json.dump(camera_metas[camera_channel]['ego_poses'],f,indent=4)
            with open(json_all_poses_path, 'w') as f:
                json.dump(camera_metas[camera_channel]['all_poses'],f,indent=4)
            with open(json_lidar_timestamps_path, 'w') as f:
                json.dump(camera_metas[camera_channel]['lidar_timestamps'],f,indent=4)


        # print("All camera data saved!")

class nus:
    def __init__(self, nusc: NuScenes):
        self.nusc = nusc

    def save_all_camera_data(self, id:int, root_save_path:str):
        scene = self.nusc.scene[id]
        first_sample = self.nusc.get("sample", scene["first_sample_token"])

        camera_channels = [
            'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
            'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
        ]
        # camera_channels = [
        #     'CAM_FRONT',
        # ]
        camera_metas = {
            'CAM_FRONT':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}}, 
            'CAM_FRONT_LEFT':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}}, 
            'CAM_FRONT_RIGHT':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}},
            'CAM_BACK':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}}, 
            'CAM_BACK_LEFT':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}}, 
            'CAM_BACK_RIGHT':{'timestamps':[],'poses':[],'intrinsics':{},'ego_poses':{},'all_poses':{},'lidar_timestamps':{}},
        }

        for camera_channel in camera_channels:
            for frame_id, sample_data in tqdm(enumerate(self._find_all_sample_data(first_sample["data"][camera_channel])),desc=f'Processing {camera_channel}'):
                sample_dir = os.path.join(root_save_path, camera_channel)
                os.makedirs(sample_dir, exist_ok=True)

                timestamps = sample_data["timestamp"]
                camera_metas[camera_channel]['timestamps'].append(timestamps)
                calibrated_sensor_data = self.nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
                ego_pose_data = self.nusc.get("ego_pose", sample_data["ego_pose_token"])

                ego_pose = {
                    'position':{
                        'x': ego_pose_data['translation'][0],
                        'y': ego_pose_data['translation'][1],
                        'z': ego_pose_data['translation'][2],
                    },
                    'heading':{
                        'w': ego_pose_data['rotation'][0],
                        'x': ego_pose_data['rotation'][1],
                        'y': ego_pose_data['rotation'][2],
                        'z': ego_pose_data['rotation'][3],
                    }
                }
                
                camera_metas[camera_channel]['all_poses'][timestamps] = ego_pose
                cam_pose = {
                    'position':{
                        'x': calibrated_sensor_data['translation'][0],
                        'y': calibrated_sensor_data['translation'][1],
                        'z': calibrated_sensor_data['translation'][2],
                    },
                    'heading':{
                        'w': calibrated_sensor_data['rotation'][0],
                        'x': calibrated_sensor_data['rotation'][1],
                        'y': calibrated_sensor_data['rotation'][2],
                        'z': calibrated_sensor_data['rotation'][3],
                    }
                }
                camera_metas[camera_channel]['poses'].append(cam_pose)

                intrinsics = np.array(calibrated_sensor_data['camera_intrinsic'])
                camera_metas[camera_channel]['intrinsics'] = {
                    'fx': intrinsics[0,0],
                    'fy': intrinsics[1,1],
                    'cx': intrinsics[0,2],
                    'cy': intrinsics[1,2]
                }

                lidar_token = nusc.get('sample', sample_data['sample_token'])['data']['LIDAR_TOP']  # 获取顶部LiDAR数据
                lidar_data = nusc.get('sample_data', lidar_token)
                lidar_timestamp = lidar_data['timestamp']
                camera_metas[camera_channel]['lidar_timestamps'][timestamps] = lidar_timestamp   

                src_path = os.path.join(nusc.dataroot, sample_data['filename'])
                dst_path = os.path.join(sample_dir, f"{frame_id:06d}.jpg")
                shutil.copy2(src_path, dst_path)

        for camera_channel in camera_channels:
            json_times_path = os.path.join(root_save_path,camera_channel,'timestamps.json')
            json_poses_path = os.path.join(root_save_path,camera_channel,'poses.json')
            json_intrinsics = os.path.join(root_save_path,camera_channel,'intrinsics.json')
            json_ego_poses_path = os.path.join(root_save_path,camera_channel,'ego_poses.json')
            json_all_poses_path = os.path.join(root_save_path,camera_channel,'all_ego_poses.json')
            json_lidar_timestamps_path = os.path.join(root_save_path,camera_channel,'lidar_timestamps.json')
            with open(json_times_path, 'w') as f:
                json.dump(camera_metas[camera_channel]['timestamps'],f,indent=4)
            with open(json_poses_path, 'w') as f:
                json.dump(camera_metas[camera_channel]['poses'],f,indent=4)
            with open(json_intrinsics, 'w') as f:
                json.dump(camera_metas[camera_channel]['intrinsics'],f,indent=4)
            with open(json_ego_poses_path, 'w') as f:
                json.dump(camera_metas[camera_channel]['ego_poses'],f,indent=4)
            with open(json_all_poses_path, 'w') as f:
                json.dump(camera_metas[camera_channel]['all_poses'],f,indent=4)
            with open(json_lidar_timestamps_path, 'w') as f:
                json.dump(camera_metas[camera_channel]['lidar_timestamps'],f,indent=4)

    def _find_all_sample_data(self, sample_data_token: str):
        """Finds all sample data from a given sample token."""
        curr_token = sample_data_token
        sd = self.nusc.get("sample_data", curr_token)
        # Rewind to first sample data
        while sd["prev"]:
            curr_token = sd["prev"]
            sd = self.nusc.get("sample_data", curr_token)
        # Forward to last sample data
        all_sample_data = [sd]
        while sd["next"]:
            curr_token = sd["next"]
            sd = self.nusc.get("sample_data", curr_token)
            all_sample_data.append(sd)
        return all_sample_data


def get_lidar_extrinsics(nusc, sample_token, lidar_channel='LIDAR_TOP'):
    sample = nusc.get('sample', sample_token)
    lidar_token = sample['data'][lidar_channel]
    lidar_data = nusc.get('sample_data', lidar_token)
    
    calibrated_sensor_token = lidar_data['calibrated_sensor_token']
    calibrated_sensor = nusc.get('calibrated_sensor', calibrated_sensor_token)
    
    translation = calibrated_sensor['translation']  # [x, y, z]
    rotation = calibrated_sensor['rotation']        # [w, x, y, z]
    
    return {
        "position": {
            "x": translation[0],
            "y": translation[1],
            "z": translation[2]
        },
        "heading": {
            "w": rotation[0],
            "x": rotation[1],
            "y": rotation[2],
            "z": rotation[3]
        }
    }, lidar_data['is_key_frame']

def get_ego_pose(nusc, sample_data_token):
    sample_data = nusc.get('sample_data', sample_data_token)
    ego_pose_token = sample_data['ego_pose_token']
    ego_pose = nusc.get('ego_pose', ego_pose_token)
    
    translation = ego_pose['translation']  # [x, y, z]
    rotation = ego_pose['rotation']        # [w, x, y, z]

    return {
        "position": {
            "x": translation[0],
            "y": translation[1],
            "z": translation[2]
        },
        "heading": {
            "w": rotation[0],
            "x": rotation[1],
            "y": rotation[2],
            "z": rotation[3]
        }
    }


def get_lidar_to_world_transform(nusc, sample_data_token, lidar_channel='LIDAR_TOP'):
    sample_data = nusc.get('sample_data', sample_data_token)
    sample_token = sample_data['sample_token']
    
    lidar_extrinsics, is_key_frame = get_lidar_extrinsics(nusc, sample_token, lidar_channel)
    
    ego_pose_info = get_ego_pose(nusc, sample_data_token)
    
    return {
        'lidar_to_vehicle': lidar_extrinsics,
        'vehicle_to_world': ego_pose_info,
    }, is_key_frame

def load_lidar_pointcloud(nusc, sample_data_token):
    sample_data = nusc.get('sample_data', sample_data_token)
    lidar_filepath = os.path.join(nusc.dataroot, sample_data['filename'])
    
    # NuScenes LiDAR: [x, y, z, intensity, ring_index]
    points = np.fromfile(lidar_filepath, dtype=np.float32).reshape(-1, 5)
    
    xyz = points[:, :3]        
    intensity = points[:, 3]   
    ring_index = points[:, 4]  
    
    return xyz, intensity, ring_index

def save_all_lidar_data_with_poses(nusc, scene, root_save_path):
    
    lidar_channel = 'LIDAR_TOP'
    lidar_dir = root_save_path
    os.makedirs(lidar_dir, exist_ok=True)
    
    print(f"Processing {lidar_channel}...")
    
    first_sample_token = scene['first_sample_token']
    first_sample = nusc.get('sample', first_sample_token)
    first_lidar_token = first_sample['data'][lidar_channel]
    
    current_lidar_token = first_lidar_token
    lidar_data = nusc.get('sample_data', current_lidar_token)
    
    while lidar_data['prev']:
        prev_data = nusc.get('sample_data', lidar_data['prev'])
        prev_sample = nusc.get('sample', prev_data['sample_token'])
        if prev_sample['scene_token'] != scene['token']:
            break
        current_lidar_token = lidar_data['prev']
        lidar_data = prev_data
    
    frame_id = 0

    timestamps = []
    poses = []
    key_frame = []
        
    while current_lidar_token:
        lidar_data = nusc.get('sample_data', current_lidar_token)
        
        sample = nusc.get('sample', lidar_data['sample_token'])
        if sample['scene_token'] != scene['token']:
            break
        
        timestamp = lidar_data['timestamp']
        
        transform_info, is_key_frame = get_lidar_to_world_transform(nusc, current_lidar_token, lidar_channel)
        poses.append(transform_info)

        # if is_key_frame:
        #     key_frame.append(f'{frame_id:06d}')
        
        xyz, intensity, _ = load_lidar_pointcloud(nusc, current_lidar_token)
        pc = PointCloud.from_xyzi_points(np.hstack([xyz, intensity.reshape(-1,1)]))
        pc.save(os.path.join(root_save_path,f'{frame_id:06d}.pcd'))
        
        timestamps.append(timestamp)
        
        if frame_id % 10 == 0:
            print(f"  Processed {frame_id} frames, current points: {len(xyz)}")
        
        current_lidar_token = lidar_data['next']
        frame_id += 1

    with open(os.path.join(lidar_dir, 'poses.json'),'w') as f:
        json.dump(poses,f,indent=4)

    with open(os.path.join(lidar_dir, 'timestamps.json'), 'w') as f:
        json.dump(timestamps,f,indent=2)

    # with open(os.path.join(lidar_dir, 'key_frame.json'),'w') as f:
    #     json.dump(key_frame,f,indent=4)
    
    print(f"Finished {lidar_channel}: {frame_id} frames")
    return poses,timestamps



def track_instance_motion(nusc, scene, instance_token):
    
    instance = nusc.get('instance', instance_token)
    category = instance['category_token']
    
    print(f"跟踪实例: {category} (token: {instance_token})")
    
    sample_token = scene['first_sample_token']
    positions = []
    timestamps = []
    velocities = []
    
    while sample_token:
        sample = nusc.get('sample', sample_token)
        
        for ann_token in sample['anns']:
            ann = nusc.get('sample_annotation', ann_token)
            if ann['instance_token'] == instance_token:
                position = ann['translation']
                timestamp = sample['timestamp']
                
                positions.append(position)
                timestamps.append(timestamp)
                
                attributes = []
                for attr_token in ann['attribute_tokens']:
                    attr = nusc.get('attribute', attr_token)
                    attributes.append(attr['name'])
                
                velocity_info = None
                for attr in attributes:
                    if 'moving' in attr or 'stationary' in attr or 'stopped' in attr:
                        velocity_info = attr
                
                velocities.append(velocity_info)
                break
        
        sample_token = sample['next']
    
    if len(positions) > 1:
        positions = np.array(positions)
        distances = []
        
        for i in range(1, len(positions)):
            dist = np.linalg.norm(positions[i] - positions[i-1])
            time_diff = (timestamps[i] - timestamps[i-1]) / 1e6  # -> s
            distances.append(dist)
        
        total_distance = sum(distances)
        total_time = (timestamps[-1] - timestamps[0]) / 1e6
        avg_speed = total_distance / total_time if total_time > 0 else 0
        
        is_dynamic = False
        for attr in set(velocities):
            if attr is not None and 'moving' in attr:
                is_dynamic = True
        
        return {
            'instance_token': instance_token,
            'category': category,
            'positions': positions.tolist(),
            'timestamps': timestamps,
            'total_distance': total_distance,
            'avg_speed': avg_speed,
            'is_dynamic': is_dynamic,
            'velocity_attributes': list(set(velocities))
        }
    
    return None

def analyze_all_instances_in_scene(nusc, scene):
    all_instances = set()
    sample_token = scene['first_sample_token']
    
    while sample_token:
        sample = nusc.get('sample', sample_token)
        for ann_token in sample['anns']:
            ann = nusc.get('sample_annotation', ann_token)
            all_instances.add(ann['instance_token'])
        sample_token = sample['next']
    
    dynamic_instances = []
    static_instances = []
    
    for instance_token in all_instances:
        motion_info = track_instance_motion(nusc, scene, instance_token)
        if motion_info:
            if motion_info['is_dynamic']:
                dynamic_instances.append(motion_info)
            else:
                static_instances.append(motion_info)
    
    print(f"\ndynamic instances: {len(dynamic_instances)}")
    print(f"static instances: {len(static_instances)}")
    
    return dynamic_instances, static_instances

def get_bbox_time(lidar_timestamp,all_dynamic_bbox:dict):
    all_bbox_time = list(all_dynamic_bbox.keys())
    for id in range(0,len(all_bbox_time)-1):
        after_time = all_bbox_time[id+1]
        before_time = all_bbox_time[id]
        if before_time <= lidar_timestamp and lidar_timestamp <= after_time:
            return before_time,after_time
    return None,None

def save_all_dynamic_cuboids(nusc, scene, root_save_path):

    os.makedirs(root_save_path,exist_ok=True)
    dynamic_instances, static_instances = analyze_all_instances_in_scene(nusc, scene)
    dynamic_instances = [dynamic_instance['instance_token'] for dynamic_instance in dynamic_instances]

    # frame_id = 0
    sample_token = scene['first_sample_token']
    all_dynamic_bbox = defaultdict(list)
    while sample_token:
        sample = nusc.get('sample', sample_token)
        for ann_token in sample['anns']:
            ann = nusc.get('sample_annotation', ann_token)
            if ann['instance_token'] in dynamic_instances:
                all_dynamic_bbox[sample['timestamp']].append(ann)
        sample_token = sample['next']
    all_dynamic_bbox = OrderedDict(sorted(all_dynamic_bbox.items()))

    with open(os.path.join(root_save_path,'dynamic_bbox.json'),'w') as f:
        json.dump(all_dynamic_bbox,f,indent=4)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="input params")
    parser.add_argument('--data_dir', type=str, help='data root dir', default='/dataset/nuscenes')
    parser.add_argument('--ids', nargs='+', type=int, help='sequence ids', default=[2])
    parser.add_argument('--save_dir', type=str, help='save dir', default='./nus_data')
    args = parser.parse_args()

    nusc = NuScenes(version='v1.0-trainval', dataroot=args.data_dir, verbose=True)

    # root_path = './temp/nus_temp'
    # nusc = NuScenes(version='v1.0-mini', dataroot='/dataset/nuscenes_mini/v1.0-mini', verbose=True)
    # ids = [0]

    nus_class = nus(nusc)

    ids = args.ids
    for id in ids:
        curr_scene = nusc.scene[id]
        nus_class.save_all_camera_data(id, root_save_path = os.path.join(args.save_dir, f'{id:03d}', 'camera'))
        save_all_lidar_data_with_poses(nusc,curr_scene,os.path.join(args.save_dir, f'{id:03d}', 'lidar'))
        save_all_dynamic_cuboids(nusc, curr_scene, os.path.join(args.save_dir, f'{id:03d}', 'annotations', 'cuboids'))
