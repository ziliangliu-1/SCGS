import numpy as np
import torch
import cv2
import os
import igraph as ig

# from src.match.SuperGluePretrainedNetwork.models.matching import Matching
# from src.match.SuperGluePretrainedNetwork.models.utils import (AverageTimer, VideoStreamer,
#                                                                 make_matching_plot_fast, frame2tensor)
from src.utils.egopose_tools import get_odom_json, pose_to_homogeneous_matrix, get_station_pose, world2camera, get_sample_pose


class match_params:
    def __init__(
        self,
    ) -> None:
        self.input=None
        self.image_glob=['*.png', '*.jpg', '*.jpeg']
        self.skip=1
        self.max_length=1000000
        self.resize=[960, 520]
        self.superglue='outdoor'
        self.max_keypoints=-1
        self.keypoint_threshold=0.005
        self.nms_radius=4
        self.sinkhorn_iterations=20
        self.match_threshold=0.2
        self.show_keypoints=False
        self.no_display=False
        self.force_cpu=False


def get_match_points(opt):
    torch.set_grad_enabled(False)
    np.random.seed(42)
    device = 'cuda' if torch.cuda.is_available() and not opt.force_cpu else 'cpu'
    config = {
        'superpoint': {
            'nms_radius': opt.nms_radius,
            'keypoint_threshold': opt.keypoint_threshold,
            'max_keypoints': opt.max_keypoints
        },
        'superglue': {
            'weights': opt.superglue,
            'sinkhorn_iterations': opt.sinkhorn_iterations,
            'match_threshold': opt.match_threshold,
        }
    }
    matching = Matching(config).eval().to(device)
    

    if len(opt.resize) == 2 and opt.resize[1] == -1:
        opt.resize = opt.resize[0:1]
    if len(opt.resize) == 2:
        print('Will resize to {}x{} (WxH)'.format(
            opt.resize[0], opt.resize[1]))
    elif len(opt.resize) == 1 and opt.resize[0] > 0:
        print('Will resize max dimension to {}'.format(opt.resize[0]))
    elif len(opt.resize) == 1:
        print('Will not resize images')
    else:
        raise ValueError('Cannot specify more than two integers for --resize')
    
    keys = ['keypoints', 'scores', 'descriptors']

    vs = VideoStreamer(opt.input, opt.resize, opt.skip,
                    opt.image_glob, opt.max_length)
    frame, ret = vs.next_frame()
    assert ret, 'Error when reading the first frame (try different --input?)'

    frame_tensor = frame2tensor(frame, device)
    last_data = matching.superpoint({'image': frame_tensor})
    last_data = {k+'0': last_data[k] for k in keys}
    last_data['image0'] = frame_tensor
    last_frame = frame
    last_image_id = 0

    timer = AverageTimer()

    frame, ret = vs.next_frame()
    timer.update('data')
    stem0, stem1 = last_image_id, vs.i - 1

    frame_tensor = frame2tensor(frame, device)
    pred = matching({**last_data, 'image1': frame_tensor})
    kpts0 = last_data['keypoints0'][0].cpu().numpy()
    kpts1 = pred['keypoints1'][0].cpu().numpy()
    matches = pred['matches0'][0].cpu().numpy()
    confidence = pred['matching_scores0'][0].cpu().numpy()
    timer.update('forward')

    valid = matches > -1
    mkpts0 = kpts0[valid] # 匹配点
    mkpts1 = kpts1[matches[valid]]

    return mkpts0,mkpts1


def make_matching_plot_with_numbers(img1, img2, points1, points2, save_path=None):
    """
    带数字标注的图像匹配可视化函数
    
    Args:
        img1: 第一张图像 (H0, W0) 或 (H0, W0, 3)
        img2: 第二张图像 (H1, W1) 或 (H1, W1, 3)  
        points1: 第一张图像的匹配点 (n, 2)
        points2: 第二张图像的匹配点 (n, 2)
        save_path: 保存路径，None表示不保存
        
    Returns:
        out: 可视化结果图像
    """
    # 处理图像格式
    if len(img1.shape) == 3:
        image0 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    else:
        image0 = img1.copy()
        
    if len(img2.shape) == 3:
        image1 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    else:
        image1 = img2.copy()
    
    H0, W0 = image0.shape
    H1, W1 = image1.shape
    margin = 10
    H, W = max(H0, H1), W0 + W1 + margin

    # 创建输出图像
    out = 255 * np.ones((H, W), np.uint8)
    out[:H0, :W0] = image0
    out[:H1, W0+margin:] = image1
    out = np.stack([out]*3, -1)

    # 转换点坐标为整数
    mkpts0 = np.round(points1).astype(int)
    mkpts1 = np.round(points2).astype(int)
    
    # 计算合适的尺寸
    sc = min(H / 640., 2.0)
    circle_radius = max(int(12 * sc), 8)
    font_scale = max(0.4 * sc, 0.3)
    font_thickness = max(int(1 * sc), 1)
    
    # 生成颜色
    num_points = len(mkpts0)
    colors_bgr = []
    for i in range(num_points):
        # 使用HSV色彩空间生成均匀分布的颜色
        hue = int(180 * i / num_points)
        hsv = np.uint8([[[hue, 255, 255]]])
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        colors_bgr.append(rgb.tolist())
    
    # 绘制带数字标注的匹配点
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(mkpts0, mkpts1), 1):
        color = colors_bgr[i-1] if i-1 < len(colors_bgr) else [0, 255, 0]
        text_num = str(i)
        
        # 第一张图像上的匹配点 - 绘制圆圈和数字
        cv2.circle(out, (x0, y0), circle_radius, color, 2, lineType=cv2.LINE_AA)
        cv2.circle(out, (x0, y0), circle_radius-2, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        
        # 计算文字位置使其居中
        (text_width, text_height), baseline = cv2.getTextSize(text_num, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        text_x0 = x0 - text_width // 2
        text_y0 = y0 + text_height // 2
        
        cv2.putText(out, text_num, (text_x0, text_y0), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
        
        # 第二张图像上的匹配点
        x1_shifted = x1 + margin + W0
        cv2.circle(out, (x1_shifted, y1), circle_radius, color, 2, lineType=cv2.LINE_AA)
        cv2.circle(out, (x1_shifted, y1), circle_radius-2, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        
        text_x1 = x1_shifted - text_width // 2
        text_y1 = y1 + text_height // 2
        
        cv2.putText(out, text_num, (text_x1, text_y1), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)

    # 保存图像
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path),exist_ok=True)
        cv2.imwrite(str(save_path), out)

    return out


def filter_match_points_largest_cliques(image_key_points,lidar_key_points, d_cmp=1,t_cmp=np.exp(-2/2)):
    """
    Args:
        image_key_points:(n,2)
        lidar_key_points:(n,2)
    使用mac过滤匹配点
    """
    def create_graph_from_matrix(adjacency_matrix, weighted=False):
        """
        从numpy邻接矩阵创建igraph图
        
        参数:
        adjacency_matrix: (n, n) numpy数组，邻接矩阵
        weighted: bool, 是否保留权重信息
        
        返回:
        igraph.Graph对象
        """
        # 确保矩阵是方阵
        n = adjacency_matrix.shape[0]
        assert adjacency_matrix.shape == (n, n), "邻接矩阵必须是方阵"
        
        # 对于无向图，确保矩阵是对称的
        if not np.allclose(adjacency_matrix, adjacency_matrix.T):
            print("警告：矩阵不对称，将使用上三角部分创建无向图")
            # 使用上三角部分
            adjacency_matrix = np.triu(adjacency_matrix) + np.triu(adjacency_matrix, 1).T
        
        if weighted:
            # 保留权重的图
            graph = ig.Graph.Weighted_Adjacency(
                adjacency_matrix.tolist(), 
                mode="undirected"
            )
        else:
            # 二进制图（只考虑连接性）
            binary_matrix = (adjacency_matrix > 0).astype(int)
            graph = ig.Graph.Adjacency(
                binary_matrix.tolist(), 
                mode="undirected"
            )
        
        return graph
    
    def find_max_cliques_from_matrix(adjacency_matrix, weighted=False, min_size=30):
        """
        从邻接矩阵寻找最大团
        
        参数:
        adjacency_matrix: numpy array, 邻接矩阵
        verbose: bool, 是否打印详细信息
        
        返回:
        tuple: (graph, max_cliques, all_cliques_info)
        """
        
        # 创建图
        graph = create_graph_from_matrix(adjacency_matrix,weighted)
        
        # 查找所有最大团
        max_cliques = graph.largest_cliques()
        return graph, max_cliques

    dist_image=image_key_points[:, np.newaxis, :] - image_key_points[np.newaxis, :, :]
    distance_image_matrix = np.sqrt(np.sum(dist_image**2, axis=2))

    dist_lidar=lidar_key_points[:, np.newaxis, :] - lidar_key_points[np.newaxis, :, :]
    distance_lidar_matrix = np.sqrt(np.sum(dist_lidar**2, axis=2))

    s_dist=np.abs(distance_image_matrix-distance_lidar_matrix)
    s_cmp=np.exp(-(s_dist)/(2*(d_cmp**2)))
    s_cmp[s_cmp < t_cmp]=0
    s_cmp[s_cmp > t_cmp]=1

    _,max_cliques=find_max_cliques_from_matrix(s_cmp)

    filter_pair=set()
    for max_clique in max_cliques:
        filter_pair.update(max_clique)
    filter_pair=list(filter_pair)

    return image_key_points[filter_pair], lidar_key_points[filter_pair]


def get_match_points_simulate(pixel_to_world_map, camera_cylinder, delta_T, T_w2b, T_b2c, mkpts_camera, mkpts_lidar):
    
    
    p_w = pixel_to_world_map[mkpts_lidar[:,1].astype(np.int32), mkpts_lidar[:,0].astype(np.int32)]
    p_c = world2camera(p_w.copy(), delta_T @ T_w2b, T_b2c.copy())
    uv = camera_cylinder.worldToImage(p_c) # uv
    uv = np.round(uv)
    
    mask = pixel_to_world_map != np.finfo(np.float32).max
    points_mask = mask[mkpts_lidar[:,1].astype(np.int32),mkpts_lidar[:,0].astype(np.int32)]
    points_mask = points_mask[:,0]
    mkpts_camera = mkpts_camera[points_mask]
    mkpts_lidar = mkpts_lidar[points_mask]  
    
    