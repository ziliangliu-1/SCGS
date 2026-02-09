import sys
sys.path.append('./')

from src.match.LightGlue.lightglue import LightGlue, SuperPoint, DISK, SIFT, ALIKED, DoGHardNet
from src.match.LightGlue.lightglue.utils import load_image, rbd

def get_match_points(image0_path, image1_path):
    # SuperPoint+LightGlue
    extractor = SuperPoint(max_num_keypoints=2048).eval().cuda()  # load the extractor
    matcher = LightGlue(features='superpoint').eval().cuda()  # load the matcher

    # # or DISK+LightGlue, ALIKED+LightGlue or SIFT+LightGlue
    # extractor = DISK(max_num_keypoints=2048).eval().cuda()  # load the extractor
    # matcher = LightGlue(features='disk').eval().cuda()  # load the matcher

    # load each image as a torch.Tensor on GPU with shape (3,H,W), normalized in [0,1]
    image0 = load_image(image0_path).cuda()
    image1 = load_image(image1_path).cuda()

    # extract local features
    feats0 = extractor.extract(image0)  # auto-resize the image, disable with resize=None
    feats1 = extractor.extract(image1)

    # match the features
    matches01 = matcher({'image0': feats0, 'image1': feats1})
    feats0, feats1, matches01 = [rbd(x) for x in [feats0, feats1, matches01]]  # remove batch dimension
    matches = matches01['matches']  # indices with shape (K,2)
    points0 = feats0['keypoints'][matches[..., 0]]  # coordinates in image #0, shape (K,2)
    points1 = feats1['keypoints'][matches[..., 1]]  # coordinates in image #1, shape (K,2)

    points0 = points0.cpu().numpy()
    points1 = points1.cpu().numpy()

    return points0, points1

if __name__ == '__main__':
    import numpy as np
    from copy import deepcopy
    import cv2
    import os
    from src.match.matcher import filter_match_points_largest_cliques

    def make_matching_plot_with_numbers(img1, img2, points1, points2, save_path=None, colors=None, ids = None, visual_error=True):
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
        # num_points = len(mkpts0)
        # colors_bgr = []
        # for i in range(num_points):
        #     # 使用HSV色彩空间生成均匀分布的颜色
        #     hue = int(180 * i / num_points)
        #     hsv = np.uint8([[[hue, 255, 255]]])
        #     rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        #     colors_bgr.append(rgb.tolist())
        
        # 绘制带数字标注的匹配点
        for (i, (x0, y0), (x1, y1), curr_color) in zip(ids, mkpts0, mkpts1, colors):
            if not visual_error and curr_color == [0, 0, 255]:
                continue

            color = curr_color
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

    image0_path = '/dataset/expriments_log/calib/ours/306/match/83/1.jpg'
    image1_path = '/dataset/expriments_log/calib/ours/306/match/83/3.jpg'
    mkpts_camera, mkpts_lidar = get_match_points(image0_path, image1_path)
    mkpts_camera = np.round(mkpts_camera)
    mkpts_lidar = np.round(mkpts_lidar)

    mkpts_camera_ori = deepcopy(mkpts_camera)
    mkpts_lidar_ori = deepcopy(mkpts_lidar)

    ori_image = cv2.imread(image0_path)
    intensities_rgb_image = cv2.imread(image1_path)
    # make_matching_plot_with_numbers(deepcopy(ori_image), deepcopy(intensities_rgb_image), deepcopy(mkpts_camera), deepcopy(mkpts_lidar), './temp/matched.jpg')

    # save points
    np.savez('./temp/matched.npz', mkpts_camera=mkpts_camera, mkpts_lidar=mkpts_lidar)

    # # load points
    # data = np.load('./temp/matched.npz')
    # mkpts_camera = data['mkpts_camera']
    # mkpts_lidar = data['mkpts_lidar']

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
        raise ValueError("No enough match points")

    p_colors = []
    idxs = []
    for idx, (p_camera, p_lidar) in enumerate(zip(mkpts_camera_ori, mkpts_lidar_ori), 1):
        if p_camera in mkpts_camera and p_lidar in mkpts_lidar:
            p_colors.append([0, 255, 0])
        else:
            p_colors.append([0, 0, 255])
        idxs.append(idx)

    make_matching_plot_with_numbers(deepcopy(ori_image), deepcopy(intensities_rgb_image), deepcopy(mkpts_camera_ori), deepcopy(mkpts_lidar_ori), './temp/matched.jpg', p_colors, idxs, visual_error=True)
    make_matching_plot_with_numbers(deepcopy(ori_image), deepcopy(intensities_rgb_image), deepcopy(mkpts_camera_ori), deepcopy(mkpts_lidar_ori), './temp/matchedfiltered.jpg', p_colors, idxs, visual_error=False)


    # p_colors = []
    # idxs = []
    # for idx, (p_camera, p_lidar) in enumerate(zip(mkpts_camera, mkpts_lidar), 1):
    #     p_colors.append([0, 255, 0])
    #     idxs.append(idx)
    # print(len(p_colors))
    # make_matching_plot_with_numbers(deepcopy(ori_image), deepcopy(intensities_rgb_image), deepcopy(mkpts_camera), deepcopy(mkpts_lidar), './temp/results.jpg', p_colors, idxs, visual_error=False)
