from PIL import Image  # 从 PIL 导入 Image 类，用来把 NumPy 图像数组转换成 PIL 图像对象
import cv2  # 导入 OpenCV，用来做单应矩阵估计、关键点对象构造、匹配可视化和图片保存
import numpy as np  # 导入 NumPy，用来做数组转换、布尔筛选和数值统计
import os  # 导入 os，用来处理保存路径和创建文件夹
from Matching_Models.RoMa.roma import roma_outdoor  # 从 RoMa 模型代码中导入 outdoor 场景使用的模型构造函数

def Roma_Init():  # 定义 RoMa 模型初始化函数，供 utils.py 中 matching_init 调用
    device = 'cuda'
    root_path = './Matching_Models/RoMa/'
    model_path = root_path + "ckpt/roma_outdoor.pth"
    dinov2_path = root_path + 'ckpt/dinov2_vitl14_pretrain.pth'
    roma_model = roma_outdoor(device=device, weights=model_path, dinov2_weights=dinov2_path)
    return roma_model


def Roma_match(image0, image1, roma_model, save_path, ransac_name, need_ransac , show_matches):  # 定义 RoMa 图像匹配函数，输入两张图和已加载模型，输出匹配点
    result_save_path = save_path + ransac_name  # 拼接匹配可视化图的保存路径，例如 save_path/top1_ransac.png
    image0_origin = image0  # 保存第一张输入图像的原始数组，后面画匹配可视化时使用
    image1_origin = image1  # 保存第二张输入图像的原始数组，后面画匹配可视化时使用
    device = 'cuda'
    W_A, H_A = image0.shape[1], image0.shape[0]  # 读取第一张图的宽和高；OpenCV/NumPy 图像 shape 通常是 [高, 宽, 通道]
    W_B, H_B = image1.shape[1], image1.shape[0]  # 读取第二张图的宽和高，用于把 RoMa 归一化坐标转回像素坐标
    image1_PIL = Image.fromarray(image0)  # 把第一张 NumPy 图像转换成 PIL 图像；RoMa 的 match 接口需要 PIL 输入
    image2_PIL = Image.fromarray(image1)  # 把第二张 NumPy 图像转换成 PIL 图像；变量名 image2_PIL 表示第二张 PIL 图
    
    warp, certainty = roma_model.match(image1_PIL, image2_PIL, device=device)  # 调用 RoMa 预测两图之间的稠密对应关系 warp 和匹配置信度 certainty
    
    matches, conf = roma_model.sample(warp, certainty, num=5000)  # 从稠密匹配结果中采样最多 5000 个匹配点，并得到每个点的置信度
    keypoints_left, keypoints_right = roma_model.to_pixel_coordinates(matches, H_A, W_A, H_B, W_B)  # 把 RoMa 输出的坐标转换成两张图各自的像素坐标
    mkpts0, mkpts1 = keypoints_left.cpu().numpy(), keypoints_right.cpu().numpy()  # 把 PyTorch Tensor 从 GPU/CPU 转成 NumPy 数组，便于 OpenCV 和后续代码处理

    n_inliers1 = 0  # 初始化内点数量；内点指通过几何一致性检查的可靠匹配点
    inliers = [None] # Default

    if len(mkpts0) > 8 and need_ransac:  # 如果匹配点数量大于 8 且要求 RANSAC，就进行几何外点剔除
        src_pts = np.float32(mkpts0).reshape(-1, 1, 2)  # 把第一张图匹配点转换成 OpenCV findHomography 需要的形状 [N,1,2]
        dst_pts = np.float32(mkpts1).reshape(-1, 1, 2)  # 把第二张图匹配点转换成 OpenCV findHomography 需要的形状 [N,1,2]
        
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.USAC_MAGSAC, 3.0, maxIters=5000, confidence=0.9999)  # 用 USAC_MAGSAC 估计单应矩阵，并返回哪些匹配点是内点
        
        if mask is not None:  # 如果 OpenCV 成功返回内点掩码，说明单应矩阵估计成功
             matchesMask = mask.ravel().tolist()  # 把形状 [N,1] 的 mask 拉平成普通 Python 列表，元素为 0 或 1
             inliers = [i for i, m in enumerate(matchesMask) if m == 1]  # 列表推导式：记录所有被判定为内点的匹配点索引
             inliers_bool = np.array(matchesMask, dtype=bool)  # 把 0/1 列表转换成布尔数组，True 表示保留该匹配点
             n_inliers1 = np.sum(inliers_bool)  # 统计 True 的数量，也就是内点数量
             mkpts0 = mkpts0[inliers_bool]  # 用布尔数组筛选第一张图中的内点坐标
             mkpts1 = mkpts1[inliers_bool]  # 用布尔数组筛选第二张图中的内点坐标
             conf = conf[inliers_bool]  # 同步筛选匹配置信度，保证置信度和保留下来的点一一对应
        else:  # 如果单应矩阵估计失败，说明匹配点几何关系不可靠
             mkpts0 = []  # 清空第一张图匹配点，表示没有可靠匹配
             mkpts1 = []  # 清空第二张图匹配点，表示没有可靠匹配
             conf = []  # 清空置信度列表
             
    inlier_keys_left = [[point[0], point[1]] for point in mkpts0]  # 把第一张图的匹配点转换成普通二维列表格式 [[x,y], ...]
    inlier_keys_right = [[point[0], point[1]] for point in mkpts1]  # 把第二张图的匹配点转换成普通二维列表格式 [[x,y], ...]
    conf = conf.tolist()  # 把 NumPy/Tensor 风格的置信度转换成普通 Python 列表，方便后续保存或序列化
    if show_matches and len(inlier_keys_left) > 5:  # 如果要求可视化且可靠匹配点超过 5 个，就绘制匹配连线图

        inlier_keypoints_left1 = [cv2.KeyPoint(point[0], point[1], 1) for point in mkpts0[inliers]]  # 把第一张图内点坐标转换成 OpenCV KeyPoint 对象
        inlier_keypoints_right1 = [cv2.KeyPoint(point[0], point[1], 1) for point in mkpts1[inliers]]  # 把第二张图内点坐标转换成 OpenCV KeyPoint 对象
        placeholder_matches = [cv2.DMatch(idx, idx, 1) for idx in range(n_inliers1)]  # 构造一组一一对应的 DMatch 对象，用于 drawMatches 画线

        image3 = cv2.drawMatches(image0_origin, inlier_keypoints_left1, image1_origin, inlier_keypoints_right1, placeholder_matches,  # 调用 OpenCV 把两张图拼在一起并画出匹配连线
                                 None)  # None 表示让 OpenCV 自动创建输出图像
            
        
        save_dir = os.path.dirname(result_save_path)  # 从完整保存路径中取出文件夹路径
        os.makedirs(save_dir, exist_ok=True)  # 创建保存文件夹；exist_ok=True 表示文件夹已存在也不报错
        cv2.imwrite(result_save_path, image3)  # 把匹配可视化图写入磁盘
        
    return inlier_keys_left, inlier_keys_right, conf  # 返回第一张图匹配点、第二张图匹配点和对应置信度


def draw_matches(im_A, kpts_A, im_B, kpts_B):  # 定义一个辅助可视化函数，用于把两组关键点画成匹配图
    kpts_A = [cv2.KeyPoint(x,y,1.) for x,y in kpts_A.cpu().numpy()]  # 把第一张图的 Tensor 关键点转成 NumPy，再逐个转成 OpenCV KeyPoint
    kpts_B = [cv2.KeyPoint(x,y,1.) for x,y in kpts_B.cpu().numpy()]  # 把第二张图的 Tensor 关键点转成 NumPy，再逐个转成 OpenCV KeyPoint
    matches_A_to_B = [cv2.DMatch(idx, idx, 0.) for idx in range(len(kpts_A))]  # 构造默认一一对应的匹配关系，第 idx 个点匹配第 idx 个点
    im_A, im_B = np.array(im_A), np.array(im_B)  # 把输入图像转换成 NumPy 数组，满足 cv2.drawMatches 的输入格式
    ret = cv2.drawMatches(im_A, kpts_A, im_B, kpts_B,  # 调用 OpenCV 画出两张图之间的匹配连线
                    matches_A_to_B, None)  # 传入匹配关系列表；None 表示输出图像由 OpenCV 创建
    return ret  # 返回画好匹配连线的图像数组
