import os  # 导入 os 标准库，用来操作文件路径、文件夹和环境变量
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = pow(2, 40).__str__()  # 设置 OpenCV 允许读取的最大图像像素数，避免读取超大图时报错
import argparse  # 导入 argparse，用来定义和解析命令行参数
import pandas as pd  # 导入 pandas 并起别名 pd，用来把结果整理成表格并保存为 Excel
import yaml  # 导入 yaml，用来读取 .yaml 配置文件
import glob  # 导入 glob，用来按照通配符批量查找文件路径
from utils import (  # 从本项目的 utils 模块中导入后面会用到的工具函数
                    find_values,  # 导入查找配置值的工具函数；本脚本当前没有直接调用，但可能为兼容保留
                    get_jpg_files,  # 导入获取 jpg 文件列表的工具函数；本脚本当前没有直接调用，但可能为兼容保留
                    load_config_parameters_new,  # 导入加载区域地图、DSM 和保存路径等参数的函数
                    computeCameraMatrix,  # 导入根据相机参数计算相机内参矩阵 K 的函数
                    crop_geo_images_with_offset,  # 导入根据先验位置裁剪参考地图和 DSM 的函数
                    dumpRotateImage,  # 导入根据航向角旋转参考地图的函数
                    retrieval_init,  # 导入初始化检索模型或检索方法参数的函数
                    matching_init,  # 导入初始化图像匹配模型或匹配方法参数的函数
                    retrieval_all,  # 导入执行候选位置检索的主函数
                    Match2Pos_all,  # 导入执行图像匹配并估计位置姿态的主函数
                    pos2error,  # 导入把预测位姿和真值位姿比较并计算误差的函数
                    visualize_final_localization,  # 导入最终定位结果可视化函数
                    save_data,  # 导入保存中间结果和调试数据的函数
                    query_data_from_file,  # 导入从文件查询数据的函数；本脚本当前没有直接调用，但可能为兼容保留
                    img_name,  # 导入从图像路径中提取统一图像名的函数
                    read_data_from_file,  # 导入读取 json/pkl 等数据文件的函数
                    normalize_angle  # 导入角度归一化函数，例如把角度限制到约定范围
                   )  # 结束 from utils import (...) 这个多行导入语句
import warnings  # 导入 warnings，用来控制 Python 警告信息是否显示
from tqdm import tqdm  # 从 tqdm 导入进度条函数，用来显示循环处理进度
import cv2  # 导入 OpenCV，用来读取图像和处理图像
import numpy as np  # 导入 NumPy 并起别名 np，用来做数组、矩阵和随机数计算
import time  # 导入 time，用来记录耗时
import json  # 导入 json，用来处理 JSON 数据；本脚本当前没有直接调用，但可能为兼容保留
from datetime import datetime  # 从 datetime 模块导入 datetime 类，用来生成当前时间字符串
warnings.filterwarnings("ignore")  # 全局忽略警告信息，避免运行输出中出现大量非关键 warning
import torch  # 导入 PyTorch，用来设置深度学习模型的随机种子和 CUDA 行为
import random  # 导入 random 标准库，用来设置 Python 自带随机数种子
import os  # 再次导入 os；重复导入不会出错，但实际只需要导入一次
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 让 CUDA 操作同步执行，方便定位 GPU 报错发生在哪一行

def seed_everything(seed=42):  # 定义一个函数，用来固定各种随机数来源；seed=42 是默认随机种子
    """  # 开始函数说明文档字符串
    Fix all possible random sources to ensure the reproducibility of the experiment  # 说明该函数用于尽量保证实验可复现
    """  # 结束函数说明文档字符串
    random.seed(seed)  # 固定 Python random 模块的随机种子
    os.environ['PYTHONHASHSEED'] = str(seed)  # 固定 Python 哈希随机化种子，str(seed) 把数字转换成字符串
    np.random.seed(seed)  # 固定 NumPy 的随机种子
    torch.manual_seed(seed)  # 固定 PyTorch CPU 上的随机种子
    torch.cuda.manual_seed(seed)  # 固定当前 CUDA 设备上的随机种子
    torch.cuda.manual_seed_all(seed)  # 固定所有 CUDA 设备上的随机种子
    
    torch.backends.cudnn.deterministic = True  # 要求 cuDNN 尽量使用确定性算法，减少重复运行差异
    torch.backends.cudnn.benchmark = False  # 关闭 cuDNN 自动寻找最快算法，避免算法选择带来不确定性
    
    import cv2  # 在函数内部再次导入 cv2；Python 会复用已导入模块，不会重复加载
    cv2.setRNGSeed(seed)  # 固定 OpenCV 内部随机数种子

seed_everything(42)

time_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")

target_imgs = [
    # "DJI_202512212147_018_train_changsha_city_300_ortho_night_DJI_20251221222009_0483_V.JPG"
    # "DJI_202512171221_003_train_changsha_village_300_ortho_day_DJI_20251217123807_0063_V.JPG"
    # "DJI_202512211108_015_test_changsha_city1_300_ortho_day_DJI_20251221111419_0016_T.JPG"
]

def get_parse():
    parser = argparse.ArgumentParser(description='UAV-Visual-Localization')
    parser.add_argument('--yaml', default='config.yaml', type=str, help='Retrieval and Matching configuration yaml file')
    parser.add_argument('--save_dir', default=r'./Result/Experiment', type=str, help='The root directory to save the results')
    parser.add_argument('--device', default='cuda', type=str, help='Inference device')
    parser.add_argument('--pose_priori', default='yp', type=str,
                        help='prior about the pose, yp: yaw and pitch, p: pitch, unknown: no pitch and yaw')
    parser.add_argument('--Ref_type', default='HIGH', type=str, help='HIGH(LOW): it is the resolution of reference map while we only offer the High type in the benchmark')
    parser.add_argument('--resize_ratio', default=0.3, type=float, help='To save inference time and memory in image matching stage')
    parser.add_argument('--crop_size_m', default=600, type=float, help='crop the size of the satellite reference map, in meter')
    parser.add_argument('--crop_gain', default=1.5, type=float, help='GSD scaling factor, adjust the retrieve crop size')
    
    parser.add_argument('--noise_yaw', default=0, type=float, help='Uniform noise range [-val, val] for Yaw (deg)')
    parser.add_argument('--noise_pitch', default=0, type=float, help='Uniform noise range [-val, val] for Pitch (deg)')
                                                         
    opt = parser.parse_args()
    
    print(opt)
    return opt


if __name__ == '__main__':
    
    opt = get_parse()
    opt.save_dir = f"{opt.save_dir}_{time_suffix}"

    with open(opt.yaml, 'r') as f:
        config = yaml.safe_load(f)
    
    All_Region = config['REGIONS']  # 从配置文件中读取所有区域名称列表
    All_Retrieval = config['RETRIEVAL_METHODS']  # 从配置文件中读取所有检索方法名称列表
    All_Matching = config['MATCHING_METHODS']  # 从配置文件中读取所有匹配方法名称列表
    split = config['SPLIT']  # 读取数据划分名称，例如 train、test 或 valid；测试集通常用于最终评估
    modality = config['MODALITY']  # 读取查询图像模态，例如 Thermal 或 Visible；该 benchmark 通常使用 Thermal
    
    # store the results  # 下面准备保存所有图像的评估结果
    all_rows = []  # 创建空列表，用来逐行收集每张图像的最终定位结果
    excel_columns = [  # 创建 Excel 表格的列名列表，列名顺序要和后面 row 的数据顺序一致
        'image_name', 'pred_err_horz(m)',  # 图像名和水平定位误差
        'err_lat(m)', 'err_lon(m)', 'err_alt(m)',  # 纬度、经度和高度方向误差
        'err_roll(deg)', 'err_pitch(deg)', 'err_yaw(deg)',  # roll、pitch、yaw 三个姿态角误差
        'pred_lat', 'pred_lon', 'pred_alt',  # 预测出的纬度、经度和高度
        'pred_pitch', 'pred_yaw', 'time_cost(s)'  # 预测出的 pitch、yaw 和总耗时
    ]  # 结束 Excel 列名列表
    
    # loop through each region and perform localization (In the benchmark we only offer the changsha region)  # 遍历每个区域并执行定位
    for region in All_Region:  # 从区域列表中逐个取出区域名，赋值给变量 region
        
        # load region-specific config and query image metadata  # 加载当前区域专属配置和查询图像元数据
        yaml_file = f'./Regions_params/{region}.yaml'  # 拼接当前区域配置文件路径，例如 ./Regions_params/changsha.yaml
        with open(yaml_file, 'r') as f:  # 打开当前区域的 YAML 配置文件
            region_config = yaml.safe_load(f)  # 读取区域 YAML 内容并转换为字典
        region_config.update(config)  # 把主配置合并进区域配置；同名键会被主配置覆盖

        region_path =  f"./Data/Thermal-UAV/{split}/{region}"  # 拼接当前区域的 UAV 图像文件夹路径
        json_file = f'./Data/metadata/{split}_{modality}.json'  # 拼接当前数据划分和模态对应的元数据 JSON 路径
        
        metadata_cache = {}  # 创建字典缓存元数据，方便后面根据图像路径快速查找真值信息
        _meta_list = read_data_from_file(json_file)  # 从 JSON 文件读取元数据列表，每个元素通常是一张图像的信息字典
        for _item in _meta_list:  # 遍历元数据列表中的每一条记录
            if 'name' in _item:  # 判断该记录中是否包含 name 字段，避免缺字段时报错
                metadata_cache[_item['name']] = _item  # 用图像名/路径作为键保存元数据，实现接近 O(1) 的快速查找

        UAV_img_list0 = []  # 创建空列表，用来收集当前区域下所有 UAV 查询图像路径
        for place in os.listdir(region_path):  # 遍历 region_path 下的地点子文件夹名称
            img_modality_path = f"{region_path}/{place}/{modality}"  # 拼接某个地点下指定模态的图像文件夹路径
            UAV_img_list0 += [f.replace('\\', '/') for f in glob.glob(os.path.join(img_modality_path, '*.JPG'))]  # 查找所有 .JPG 图像，并把 Windows 反斜杠路径替换成统一的正斜杠
            
        # use the 'TEST_INTERVAL' to adjust the number of test samples  # 根据 TEST_INTERVAL 抽样，控制实际测试图像数量
        UAV_img_list = UAV_img_list0[0::region_config['TEST_INTERVAL']]  # Python 切片语法 start:stop:step；这里从第 0 张开始，每隔 TEST_INTERVAL 取一张
        
        # if use whitelist, filter the UAV_img_list by the target_imgs  # 如果白名单非空，就只保留白名单中的图像
        if len(target_imgs) > 0:  # 判断白名单列表长度是否大于 0；大于 0 表示启用白名单
            UAV_img_list = [p for p in UAV_img_list if os.path.basename(p) in target_imgs]  # 列表推导式：只保留文件名在 target_imgs 中的路径
            
            print(f"\n[INFO] whitelist is enabled, only processing {len(UAV_img_list)} images:")  # 打印白名单启用提示和将处理的图像数量
            
            for p in UAV_img_list:  # 遍历被白名单筛选后的图像路径
                print(f"  -> {os.path.basename(p)}")  # 只打印文件名，方便人工核对
            
            if len(UAV_img_list) == 0:  # 如果筛选后没有任何图像，说明白名单可能写错
                print("[WARNING] No matching images found. Please check the file names for accuracy!")  # 打印警告信息，提醒检查文件名

        method_dict = {}  # 创建字典，用来保存当前检索方法、匹配方法、模型对象和相关参数
        
        # loop through each retrieval method  # 遍历所有检索方法
        for retrieval_index in range(len(All_Retrieval)):  # 用索引遍历检索方法列表；retrieval_index 是当前方法的下标
            
            # skip these two retrieval methods since they share the DINOv2 backbone with the matching stage and require special handling  # 下面两个方法要和匹配阶段共享 DINOv2 主干，因此暂时跳过普通初始化
            if All_Retrieval[retrieval_index] != 'MINIMA_Roma_DINOv2' and All_Retrieval[retrieval_index] != 'Roma_DINOv2':  # 如果当前检索方法不是两个特殊方法，就走普通初始化流程
                # Retrieval method  # 设置并初始化检索方法
                method_dict['retrieval_method'] = All_Retrieval[retrieval_index]  # 把当前检索方法名称写入 method_dict
                method_dict = retrieval_init(method_dict, region_config)  # 初始化检索模块，并把模型或参数继续保存回 method_dict
                
            # loop through each matching method  # 对当前检索方法，继续遍历所有匹配方法
            for match_index in range(len(All_Matching)):  # 用索引遍历匹配方法列表；match_index 是当前匹配方法的下标
                # Matching method  # 设置并初始化匹配方法
                method_dict['matching_method'] = All_Matching[match_index]  # 把当前匹配方法名称写入 method_dict
                method_dict = matching_init(method_dict)  # 初始化匹配模块，并把模型或参数继续保存回 method_dict

                # special handling for the MINIMA_Roma_DINOv2 retrieval method and the Roma_DINOv2 retrieval method since they share the DINOv2 backbone with the matching stage  # 特殊处理共享 DINOv2 主干的检索方法
                # the duplicate use of DINOv2 backbone will lower the memory usage  # 共享主干可以避免重复加载 DINOv2，从而降低显存占用
                if All_Retrieval[retrieval_index] == 'MINIMA_Roma_DINOv2':  # 如果当前检索方法是 MINIMA_Roma_DINOv2
                    method_dict['retrieval_method'] = All_Retrieval[retrieval_index]  # 把特殊检索方法名称写入 method_dict
                    method_dict = retrieval_init(method_dict, region_config, DINOv2_shared=method_dict['matching_model'].model.encoder.dinov2_vitl14[0])  # 用匹配模型中的 DINOv2 编码器初始化检索模块，实现共享
                elif All_Retrieval[retrieval_index] == 'Roma_DINOv2':  # 如果当前检索方法是 Roma_DINOv2
                    method_dict['retrieval_method'] = All_Retrieval[retrieval_index]  # 把特殊检索方法名称写入 method_dict
                    method_dict = retrieval_init(method_dict, region_config, DINOv2_shared=method_dict['matching_model'].encoder.dinov2_vitl14[0])  # 用匹配模型中的 DINOv2 编码器初始化检索模块，实现共享

                # read the 2D reference map as well as the corresponding DSM data  # 读取二维参考地图以及对应的 DSM 高程数据
                ref_map_full, dsm_map_full, save_path0, ref_resolution = load_config_parameters_new(region_config, opt, region)  # 加载完整参考图、完整 DSM、基础保存路径和参考图分辨率

                # deal withthe UAV query images one by one  # 逐张处理 UAV 查询图像
                for index, uav_path in enumerate(tqdm(UAV_img_list, desc=f"{region}", unit="image")):  # enumerate 同时返回序号和图像路径；tqdm 显示进度条
                    place = os.path.basename(os.path.dirname(os.path.dirname(uav_path)))  # 从图像路径中向上取两级目录，得到地点名称
                    print('Region: {} Place: {} Pic: {} Ratio: {:.1f}%'.format(region, place, os.path.basename(uav_path),  # 打印当前处理进度；format 会把变量填入 {} 占位符
                                                                    index / len(UAV_img_list) * 100))  # 计算当前图像序号占总图像数的百分比
                    
                    VG_pkl_path = '{}/{}/pkl_{}/VG_data_{}.pkl'. format(opt.save_dir, region, place, img_name(uav_path))  # 拼接当前图像的 pkl 结果文件路径
                    if os.path.exists(VG_pkl_path):  # 如果该 pkl 文件已经存在，说明这张图可能处理过
                        continue  # 跳过当前图像，进入下一张图像的循环

                    save_path = '{}/{}/{}'.format(save_path0, place, img_name(uav_path))  # 拼接当前图像的详细结果保存文件夹
                    os.makedirs(save_path, exist_ok=True)  # 创建保存文件夹；exist_ok=True 表示文件夹已存在也不报错
                    
                    if uav_path in metadata_cache:  # 判断当前图像路径是否能在元数据缓存中找到
                        truePos = metadata_cache[uav_path]  # 取出当前图像的真实位置和姿态信息
                    else:  # 如果元数据中找不到当前图像路径
                        raise IndexError(f"Query name {uav_path} not found in metadata.")  # 主动抛出错误，提示元数据缺失

                    noisyPos = truePos.copy()  # 复制真实位姿字典，后面可能在副本上加入噪声，避免修改原始真值
                    if opt.noise_yaw > 0 or opt.noise_pitch > 0:  # 如果 yaw 或 pitch 噪声范围大于 0，就模拟不准确的姿态先验
                        # uniform noise for yaw and pitch  # 为 yaw 和 pitch 生成均匀分布随机噪声
                        yaw_noise = np.random.uniform(-opt.noise_yaw, opt.noise_yaw)  # 从 [-noise_yaw, noise_yaw] 区间随机采样 yaw 噪声
                        pitch_noise = np.random.uniform(-opt.noise_pitch, opt.noise_pitch)  # 从 [-noise_pitch, noise_pitch] 区间随机采样 pitch 噪声
                        
                        noisyPos['yaw'] = normalize_angle(truePos['yaw'] + yaw_noise)  # 把 yaw 噪声加到真实 yaw 上，并归一化到合法角度范围
                        noisyPos['pitch'] = np.clip(truePos['pitch'] + pitch_noise, -90.0, 90.0)  # 把 pitch 噪声加到真实 pitch 上，并限制在 [-90, 90] 度范围内
                    
                    K = computeCameraMatrix(truePos)  # 根据真实相机参数计算相机内参矩阵 K
                    uav_image = cv2.imread(uav_path)  # 使用 OpenCV 从文件路径读取 UAV 查询图像，结果是 NumPy 数组

                    # crop the reference map and DSM  # 根据先验位置裁剪参考地图和 DSM，减少后续检索/匹配范围
                    ref_map0, dsm_map0, temp_config = crop_geo_images_with_offset(  # 调用裁剪函数，返回裁剪后的参考图、DSM 和更新后的临时配置
                        region, region_config, opt, noisyPos, ref_map_full, dsm_map_full  # 传入区域名、配置、参数、带噪声位姿、完整参考图和完整 DSM
                    )  # 结束 crop_geo_images_with_offset 函数调用

                    # use the noisy prior to rotate the reference map  # 如果使用 yaw 先验，就根据带噪声 yaw 旋转参考地图
                    if opt.pose_priori == 'yp':  # 判断姿态先验模式是否同时使用 yaw 和 pitch
                        ref_map, matRotation = dumpRotateImage(ref_map0, noisyPos['yaw'])  # 按 yaw 旋转参考地图，并得到旋转矩阵
                    else:  # 如果不使用 yaw 先验旋转
                        ref_map = ref_map0  # 直接使用未旋转的裁剪参考图
                        matRotation = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)  # 构造 2x3 单位仿射矩阵，表示“不旋转、不平移”

                    VG_time0 = time.time()  # 记录视觉定位流程开始时间，用于计算总耗时

                    prior_pitch_value = noisyPos['pitch']  # 取出带噪声的 pitch 先验，后面传给匹配/位姿估计模块
                    # Step 1: Retrieval  # 第一步：在参考地图中检索可能的位置候选
                    IR_order, refLocX, refLocY, PDE_list, cut_W_list, cut_H_list, fineScale, retrieval_time, sorted_score = retrieval_all(  # 执行检索，返回候选排序、候选坐标、裁剪尺寸、尺度和分数等
                        ref_map, uav_path, noisyPos, ref_resolution, matRotation, save_path, opt, region, temp_config, method_dict  # 传入参考图、查询图路径、先验位姿、分辨率、旋转矩阵、保存路径、配置和方法参数
                    )  # 结束 retrieval_all 函数调用

                    # Step 2: Matching  # 第二步：对候选区域做图像匹配，并估计相机位置和姿态
                    BLH_list, inliners_list, match_time, pnp_time, reproj_error_list, retrieval_score_subset, angle_list, uncertainty_list = Match2Pos_all(  # 执行匹配和位姿求解，返回多个候选位姿及其质量指标
                        opt, region, temp_config, uav_image, fineScale, K, ref_map, dsm_map0, refLocY, refLocX,  # 传入运行参数、区域、临时配置、UAV 图、尺度、相机内参、参考图、DSM 和候选坐标
                        cut_H_list, cut_W_list,  # 传入每个候选裁剪区域的高度和宽度
                        save_path, method_dict, matRotation,  # 传入保存路径、方法参数和参考图旋转矩阵
                        retrieval_scores=sorted_score,  # 用关键字参数传入检索分数，便于匹配阶段参考候选质量
                        prior_pitch=prior_pitch_value  # 用关键字参数传入 pitch 先验，辅助位姿估计
                    )  # 结束 Match2Pos_all 函数调用
                    
                    # Step 3: error calculation and Position Selection  # 第三步：从候选位姿中选择最终结果，并计算误差
                    detailed_error_dict, pred_error_horz, _ = pos2error(  # 计算详细误差字典、水平误差；第三个返回值这里用 _ 表示不关心
                        truePos, BLH_list, inliners_list, reproj_error_list, retrieval_score_subset, angle_list, uncertainty_list  # 传入真实位姿、候选位姿和各类候选质量指标
                    )  # 结束 pos2error 函数调用

                    VG_time_cost = time.time() - VG_time0  # 用当前时间减去开始时间，得到当前图像视觉定位总耗时
                    
                    # print the result and store in row to be saved in excel  # 打印结果，并把结果整理成一行，之后保存到 Excel
                    print('pred_error_horz: {:.4f} m'.format(pred_error_horz))  # 打印水平定位误差，保留 4 位小数
                    if detailed_error_dict:  # 如果详细误差字典非空，表示定位成功并有有效结果
                        pred_yaw = detailed_error_dict.get('pred_yaw', float('nan'))  # 从字典中读取预测 yaw；如果没有该键，则返回 NaN
                        gt_yaw = truePos.get('yaw', float('nan'))  # 从真值字典中读取真实 yaw；如果没有该键，则返回 NaN
                        
                        print(f"  -> Yaw Comparison | Pred: {pred_yaw:6.2f}° | GT: {gt_yaw:6.2f}° | Err: {detailed_error_dict['err_yaw']:6.2f}°")  # 打印预测 yaw、真实 yaw 和 yaw 误差，格式化为固定宽度和两位小数
                        
                        print("------------------------------------------------------------------------------")  # 打印分隔线，让终端输出更容易阅读

                        pred_pos = {  # 创建预测位置字典，用于后续可视化
                            'lon': detailed_error_dict['pred_lon'],  # 保存预测经度
                            'lat': detailed_error_dict['pred_lat'],  # 保存预测纬度
                            'yaw': detailed_error_dict.get('pred_yaw')  # 保存预测 yaw；get 找不到键时默认返回 None
                        }  # 结束 pred_pos 字典
                        
                        row = [  # 创建一行结果数据，顺序必须与 excel_columns 一致
                            img_name(uav_path), pred_error_horz,  # 写入图像名和水平定位误差
                            detailed_error_dict['err_lat'], detailed_error_dict['err_lon'], detailed_error_dict['err_alt'],  # 写入纬度、经度和高度误差
                            detailed_error_dict['err_roll'], detailed_error_dict['err_pitch'], detailed_error_dict['err_yaw'],  # 写入姿态角误差
                            detailed_error_dict['pred_lat'], detailed_error_dict['pred_lon'], detailed_error_dict['pred_alt'],  # 写入预测纬度、经度和高度
                            detailed_error_dict['pred_pitch'], detailed_error_dict['pred_yaw'], VG_time_cost  # 写入预测 pitch、预测 yaw 和耗时
                        ]  # 结束 row 列表
                        all_rows.append(row)  # 把当前图像的结果追加到总结果列表中
                    else:  # 如果 detailed_error_dict 为空，说明定位失败或没有可用预测
                        print(f"  -> Localization Failed for {img_name(uav_path)}")  # 打印当前图像定位失败的信息
                        pred_pos = {'lon': None, 'lat': None, 'yaw': None}  # 构造空预测结果，供可视化函数识别失败状态
                        row = [img_name(uav_path)] + [None]*12 + [VG_time_cost]  # 创建失败结果行：图像名 + 12 个空值 + 耗时
                        all_rows.append(row)  # 把失败结果也加入总结果，保证 Excel 中能看到失败样本
                        
                    # Visualization  # 可视化最终定位结果
                    vis_save_path = os.path.join(save_path, 'final_result_vis.jpg')  # 拼接最终可视化图片的保存路径
                    if config['SHOW_RETRIEVAL_RESULT']:  # 如果配置中允许显示/保存检索定位可视化结果
                        visualize_final_localization(ref_map0, uav_image, truePos, pred_pos, temp_config, region, vis_save_path, opt)  # 生成并保存最终定位可视化图
                        
                    # Save to pkl for detailed analysis and debugging  # 保存 pkl 文件，方便后续详细分析和调试
                    save_data(VG_pkl_path,  # 调用保存函数，第一个参数是 pkl 保存路径
                              opt=opt,  # 保存命令行参数对象
                              region_config=temp_config,  # 保存当前图像对应的临时区域配置
                              img_path=uav_path,  # 保存当前 UAV 图像路径
                              truePos=truePos,  # 保存真实位置和姿态
                              noisyPos=noisyPos,  # 保存加入噪声后的先验位置和姿态
                              refLocX=refLocX,  # 保存检索候选在参考图中的 X 坐标
                              refLocY=refLocY,  # 保存检索候选在参考图中的 Y 坐标
                              IR_order=IR_order,  # 保存检索候选排序结果
                              PDE=PDE_list,  # 保存检索阶段产生的 PDE 相关结果
                              inliners=inliners_list,  # 保存每个候选匹配中的内点数量或内点列表
                              BLH_list=BLH_list,  # 保存每个候选估计出的 BLH 位姿结果
                              detailed_error_dict=detailed_error_dict,  # 保存详细误差信息，便于后续分析
                              reproj_error_list=reproj_error_list,  # 保存每个候选的重投影误差
                              angle_list=angle_list,  # 保存每个候选的角度相关指标
                              retrieval_time=retrieval_time,  # 保存检索阶段耗时
                              match_time=match_time,  # 保存图像匹配阶段耗时
                              pnp_time=pnp_time,  # 保存 PnP 位姿求解阶段耗时
                              total_time=VG_time_cost)  # 保存当前图像从检索到误差计算的总耗时，并结束 save_data 调用
                    
    # Save all results to one excel to easy to check  # 把所有图像的汇总结果保存到一个 Excel 文件，方便查看
    if len(all_rows) > 0:  # 如果总结果列表里至少有一行数据
        df = pd.DataFrame(all_rows, columns=excel_columns)  # 用 pandas 把二维列表转换成表格，并指定列名
        os.makedirs(opt.save_dir, exist_ok=True)  # 确保总结果保存目录存在
        excel_path = os.path.join(opt.save_dir, 'Detailed_6DOF_Results.xlsx')  # 拼接 Excel 文件保存路径
        df.to_excel(excel_path, index=False)  # 保存为 Excel；index=False 表示不额外保存 pandas 自动生成的行号
        print(f'All results saved to: {excel_path}')  # 打印 Excel 保存路径
    else:  # 如果没有任何结果行
        print('No results to save')  # 打印提示，说明没有可保存的结果
