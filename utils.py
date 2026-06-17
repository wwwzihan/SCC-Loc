from PIL import Image  # 导入 PIL 图像类，用于图像读取、裁剪结果转换和大图像像素限制设置。
Image.MAX_IMAGE_PIXELS = None  # 参考图可能是超大幅遥感图，关闭 PIL 的安全像素上限，避免读取大图时报错。
from Matching_Models.RoMa.demo.Roma_match1 import Roma_Init, Roma_match  # 导入 RoMa 匹配模型的初始化和匹配接口。
# from Matching_Models.MINIMA.load_model import load_loftr, load_roma, load_sp_lg
from Matching_Models.MINIMA.MINIMA_match1 import MINIMA_Init, MINIMA_match  # 导入 MINIMA 系列匹配模型的初始化和匹配接口。
from Matching_Models.RoMaV2.demo.RoMaV2_match import RoMaV2_Init, RoMaV2_match  # 导入 RoMaV2 匹配模型的初始化和匹配接口。
from pyproj import Transformer  # 导入坐标系转换器，用于经纬度和 UTM 坐标互转。
import shutil  # 导入文件复制工具，用于复制原图或结果文件。
import glob  # 导入通配符文件搜索工具，用于批量查找 JPG 图像。
import pickle  # 导入二进制序列化工具，用于保存和读取中间结果。
from matplotlib import pyplot as plt  # 导入绘图库接口，用于保存检索结果可视化图。
import matplotlib.cm as cm # 预留 colormap 工具，后续可视化匹配/热力图时可直接复用。
from Retrieval_Models.multi_model_loader import get_Model  # 导入检索模型加载入口，用于按配置初始化检索网络。
import math  # 导入数学库，用于向上取整等标量数学计算。
import json  # 导入 JSON 工具，用于读取元数据文件。
from Retrieval_Models.feature_extract import *  # 导入检索特征提取函数，供 retrieval_all 调用。
import os  # 导入路径和文件系统工具，用于路径拼接、目录创建和存在性判断。
import random  # 导入随机数工具，用于模拟裁剪中心偏移。

import time  # 导入计时工具，用于统计检索、匹配和 PnP 耗时。
import cv2  # 导入 OpenCV，用于图像处理、几何估计、PnP 和可视化。
from math import sqrt  # 导入平方根函数，用于 GSD 和距离计算。
import numpy as np  # 导入 NumPy，用于数组、矩阵、掩码和数值计算。
from PIL import Image  # 导入 PIL 图像类，用于图像读取、裁剪结果转换和大图像像素限制设置。
import tifffile  # 导入 TIFF 读取工具，用于读取大幅卫星图和 DSM。
from scipy.optimize import least_squares  # 导入最小二乘优化器，用于细化 PnP 位姿。
from scipy.spatial import Voronoi, Delaunay  # 导入空间结构工具，用于 Voronoi 密度和 Delaunay 拓扑筛选。
from scipy.spatial.distance import cdist  # 导入成对距离计算函数，用于候选位置空间投票。


def normalize_angle(angle):  # 把任意角度折回 [-180, 180)，便于计算最短角度误差。
    """把角度归一化到 [-180, 180)，用于计算跨越 180/-180 边界时的最短角度差。"""
    # 先整体平移 180 度再取模，可以把任意角度折回一个 360 度周期内。
    angle = (angle + 180) % 360 - 180  # 归一化后的角度，范围为 [-180, 180)。
    # 返回值保留正负号，表示预测角相对真值是顺时针还是逆时针偏差。
    return angle  # 返回归一化后的角度，供姿态误差计算使用。


def calculate_6dof_errors(truePos, pred_BLH, pred_angle):  # 计算预测经纬高和姿态角相对真值的 6 自由度误差。
    """
    计算最终定位结果的 6DoF 误差：水平误差、垂直误差，以及 roll/pitch/yaw 三个姿态角误差。
    """
    # 如果候选没有成功解出经纬度或姿态角，后续误差没有物理意义，直接返回 None。
    if pred_BLH['B'] is None or pred_angle is None:
        return None  # 返回 None 表示当前样本没有可评估的有效结果。

    # 纬度方向 1 度约等于 111320 米，因此纬度差可以直接近似换算成南北向米制误差。
    err_lat_m = (pred_BLH['B'] - truePos['lat']) * 111320  # 纬度方向误差，单位是米，正负表示南北方向偏差。
    # 经度方向的米制长度会随纬度缩放，所以要乘以 cos(lat) 得到东西向误差。
    err_lon_m = (pred_BLH['L'] - truePos['lon']) * 111320 * np.cos(np.deg2rad(truePos['lat']))  # 经度方向误差，单位是米，已按当前纬度做 cos 缩放。
    # 水平误差是南北向误差和东西向误差组成的平面欧氏距离。
    err_horz = np.sqrt(err_lat_m**2 + err_lon_m**2)  # 水平定位误差，由南北向和东西向误差合成。

    # 高程只关心绝对误差，不区分预测高度偏高还是偏低。
    err_alt = abs(pred_BLH['H'] - truePos['abs_height'])  # 高度绝对误差，单位是米。

    # 数据里如果没有 roll/pitch/yaw 字段，就按 0 度真值处理，避免缺字段导致评估中断。
    true_roll = truePos.get('roll', 0)  # 真实 roll 角；元数据缺失时默认 0 度。
    true_pitch = truePos.get('pitch', 0)  # 真实 pitch 角；元数据缺失时默认 0 度。
    true_yaw = truePos.get('yaw', 0)  # 真实 yaw 角；元数据缺失时默认 0 度。

    # 姿态角误差先做差，再归一化到最短角度差，最后取绝对值得到误差幅度。
    err_roll = abs(normalize_angle(pred_angle[0] - true_roll))  # roll 角最短角度误差，单位是度。
    err_pitch = abs(normalize_angle(pred_angle[1] - true_pitch))  # pitch 角最短角度误差，单位是度。
    err_yaw = abs(normalize_angle(pred_angle[2] - true_yaw))  # yaw 角最短角度误差，单位是度。

    # 返回详细字段，既保留误差，也保留最终预测值，方便写入结果表或后续可视化。
    return {  # 把误差和预测值打包成字典，方便保存到表格或 pkl。
        'err_horz': err_horz,  # 水平定位误差，单位米。
        'err_lat': err_lat_m,  # 纬度方向误差，单位米。
        'err_lon': err_lon_m,  # 经度方向误差，单位米。
        'err_alt': err_alt,  # 高度误差，单位米。
        'err_roll': err_roll,  # roll 姿态误差，单位度。
        'err_pitch': err_pitch,  # pitch 姿态误差，单位度。
        'err_yaw': err_yaw,  # yaw 姿态误差，单位度。
        'pred_lat': pred_BLH['B'],  # 预测纬度，单位度。
        'pred_lon': pred_BLH['L'],  # 预测经度，单位度。
        'pred_alt': pred_BLH['H'],  # 预测高度，单位米。
        'pred_roll': pred_angle[0],  # 预测 roll 角，单位度。
        'pred_pitch': pred_angle[1],  # 预测 pitch 角，单位度。
        'pred_yaw': pred_angle[2]  # 预测 yaw 角，单位度。
    }  # 结束误差结果字典。


def select_best_index_fusion(inliers_list, reproj_error_list, retrieval_score_list,  # 融合多个候选质量指标，选择最终定位候选。
                             uncertainty_list, BLH_list,
                             voting_radius=20.0):
    """
    CD-RAPS Strategy：从多个候选定位结果中选择最可信的候选下标。函数融合内点数量、重投影误差、
    位姿不确定性、检索分数和空间一致性投票；其中内点数量和检索分数越大越好，重投影误差和位姿不确定性越小越好。

    所有输入列表按候选顺序一一对应。第 i 个候选的位置是 BLH_list[i]，内点数量是 inliers_list[i]，
    重投影误差是 reproj_error_list[i]，检索分数是 retrieval_score_list[i]，位姿不确定性是 uncertainty_list[i]。
    BLH_list 的元素通常是 {'B': lat, 'L': lon, 'H': alt}，其中 B 是纬度、L 是经度、H 是高度。

    voting_radius 是空间投票半径，单位为米。函数会把候选经纬度近似换算到米制平面坐标，如果多个高质量候选
    在该半径内聚集，就给它们额外加分。返回值是最终候选下标，后续会用 BLH_list[返回值] 作为最终预测位置。
    """
    n_candidates = len(inliers_list)  # 候选总数由内点数量列表决定；其他列表应与它保持同样长度和顺序。
    # 没有候选时返回 0 是兜底行为；正常流程里上游应保证至少有一个候选窗口。
    if n_candidates == 0: return 0

    # 统一转成 numpy 数组，方便后面对所有候选做 mask、归一化和加权计算。
    inliers = np.array(inliers_list, dtype=np.float32)  # 每个候选的 RANSAC/PnP 内点数量；越多说明几何支持越强。
    errors = np.array(reproj_error_list, dtype=np.float32)  # 每个候选的平均重投影误差，通常单位是像素；越小越好。

    # uncertainty_list 可能包含 None；先转换成 nan，后面用 np.isfinite 统一过滤。
    unc_temp = []  # 临时列表，用来存放已经把 None 转成 nan 的不确定性数值。
    for u in uncertainty_list:  # 逐个处理每个候选的位姿不确定性。
        if u is None: unc_temp.append(np.nan)  # None 表示该候选没有有效不确定性，转成 nan 便于后面过滤。
        else: unc_temp.append(u)  # 正常数值直接保留。
    uncertainties = np.array(unc_temp, dtype=np.float32)  # 转成 NumPy 数组后可与其他指标一起做有限性判断。

    # 检索分数作为一个独立维度参与融合，长度需要和候选顺序保持一致。
    r_scores = np.array(retrieval_score_list, dtype=np.float32)  # 检索阶段的相似度分数；通常越大说明候选区域越像查询图。

    # 基础有效候选要求 PnP 内点数、重投影误差和位姿不确定性都是真实有限数值。
    valid_mask = np.isfinite(inliers) & np.isfinite(errors) & np.isfinite(uncertainties)  # True 表示该候选有完整可用的几何质量指标。

    if not np.any(valid_mask): # 如果没有任何有效候选，就退化为只按内点数量选一个最可能的候选。
        return np.argmax(np.nan_to_num(inliers, nan=-1.0, posinf=-1.0, neginf=-1.0))  # 没有完整质量指标时，返回内点数量最大的候选下标。

    def normalize_dim(data, mask, mode='positive'):  # 把某个候选质量指标归一化成 0 到 1 的得分。
        # 归一化的作用是把原始指标转换成统一评分尺度，不然各个指标的单位尺度不同导致后续无法加权。
        # 这里额外要求 data > 0，是为了避免 0、负值这类无效质量指标参与 min-max 范围估计。
        mask = mask & (data > 0)  # 在原有有效候选基础上，只保留该指标本身为正的候选。
        valid_data = data[mask]  # 取出真正参与 min-max 范围估计的数值。

        # 如果该指标没有任何有效值，就返回全 0，表示它不为任何候选贡献得分。
        if len(valid_data) == 0:
            return np.zeros_like(data)  # 返回全 0 分数，表示这个指标无法区分候选优劣。

        # min-max 归一化只在有效候选上估计范围，避免无效候选污染尺度。
        d_min = np.min(valid_data)  # 有效候选中该指标的最小值，作为归一化下界。
        d_max = np.max(valid_data)  # 有效候选中该指标的最大值，作为归一化上界。
        d_range = d_max - d_min  # 最大值和最小值的差；用于把原始数值线性缩放到 0 到 1。

        # 无效位置保持 0 分，只有 mask=True 的候选会被写入归一化得分。
        norm_data = np.zeros_like(data)  # 初始化归一化结果数组，长度与原始候选数量一致。

        if d_range < 1e-6:
            # 所有有效候选在这个指标上几乎相同，说明它无法区分优劣，统一给有效候选 1 分。
            norm_data[mask] = 1.0
        else:
            if mode == 'positive': # positive说明指标越大越可信，比如inliers_list 和 retrieval_score
                norm_data[mask] = (data[mask] - d_min) / d_range  # 这里是做min-max归一化，这样最小的变成0，最大的变成1.
            else: # negative说明指标越小越可信，比如 reproj_error_list 和 uncertainty_list
                norm_data[mask] = 1.0 - (data[mask] - d_min) / d_range

        return norm_data  # 返回与原始候选列表同长度的 0 到 1 分数数组。

    norm_inliers = normalize_dim(inliers, valid_mask, mode='positive')  # 内点数量越大越好，所以按正向指标归一化。
    norm_errors = normalize_dim(errors, valid_mask, mode='negative')  # 重投影误差越小越好，所以按反向指标归一化。
    norm_unc = normalize_dim(uncertainties, valid_mask, mode='negative')  # 位姿不确定性越小越好，所以按反向指标归一化。

    # 检索分数可能独立于 PnP 是否成功，因此用自己的有限值 mask 做归一化。
    r_mask = np.isfinite(r_scores)  # 检索分数只要求自身不是 nan 或 inf。
    norm_retrieval = normalize_dim(r_scores, r_mask, mode='positive')  # 检索相似度越高越好，按正向指标归一化。

    # 基础融合得分：几何质量占主要权重，检索分数作为辅助参考。
    base_scores = (
        (0.20 * norm_inliers) +  # 内点数量越多，候选位置得分越高
        (0.35 * norm_errors) +  # 重投影误差越小，候选位置得分越高
        (0.35 * norm_unc) +  # 位姿不确定性越小，候选位置得分越高
        (0.10 * norm_retrieval)  # 检索分数越高，候选位置得分越高
    )

    final_scores = np.full(n_candidates, -1.0, dtype=np.float32)  # 先给所有候选一个无效分数，避免失败候选在 argmax 时被选中。
    final_scores[valid_mask] = base_scores[valid_mask]  # 只把有效候选替换成真实融合分，失败候选继续保持 -1。

    valid_indices = np.where(valid_mask)[0]  # 取出有效候选在原始候选列表中的下标，后面空间投票仍要回写到这些原始位置。

    if len(valid_indices) <= 1:
        return np.argmax(final_scores) # 只有一个有效候选时没有空间一致性可比较，直接返回基础融合分最高的下标。

    coords = []  # 保存可参与空间投票的候选经纬度，元素形式为 [纬度, 经度]。
    spatial_valid_indices = []  # 保存这些候选在原始候选列表中的下标，便于把投票分数写回 final_scores。

    for idx in valid_indices:
        # idx 是原始候选列表中的下标；valid_indices 已经排除了基础数值指标无效的候选。
        b = BLH_list[idx].get('B')
        # 读取当前候选的 B 坐标，也就是纬度；用 get 可以在缺少 'B' 字段时返回 None，而不是直接触发 KeyError。
        l = BLH_list[idx].get('L')
        # 读取当前候选的 L 坐标，也就是经度；后续空间投票只需要平面位置，所以这里不读取高度 H。
        if b is not None and l is not None:
            # 只有经纬度都存在的候选才能参与空间距离计算；缺少任一坐标时，该候选保留基础分数但不参与空间投票。
            coords.append([b, l])
            # 将当前候选的位置保存为 [纬度, 经度]，后面会转成数组并近似换算到米制坐标。
            spatial_valid_indices.append(idx)
            # coords 只保存有坐标的候选，因此需要同步记录其原始下标，方便后面把空间投票结果写回 final_scores。

    if not coords:
        # 所有有效候选都缺少经纬度时，空间投票无法进行，退化为基础融合分选择。
        return np.argmax(final_scores)  # 返回基础融合分最高的候选下标。

    # 转成数组后可以向量化做经纬度到局部米制坐标的换算。
    coords = np.array(coords)  # 形状为 [N, 2]，第 0 列是纬度，第 1 列是经度。
    spatial_valid_indices = np.array(spatial_valid_indices)  # 形状为 [N]，记录 coords 中每一行对应的原始候选下标。

    # 经纬度单位是度，不能直接用欧氏距离比较；这里做局部近似，转成以米为单位的二维坐标。
    mean_lat = coords[0, 0]  # 取第一个候选的纬度作为局部参考纬度；候选范围很小时这样近似足够。
    lat_scale = 111320.0  # 1 度纬度约等于 111320 米，用于把纬度差换算成南北方向米数。
    lon_scale = 111320.0 * np.cos(np.deg2rad(mean_lat))  # 1 度经度对应的米数会随纬度缩短，因此乘以 cos(参考纬度)。deg2rad把纬度从度换成弧度。

    # 以第一个候选为局部原点，把纬度差/经度差换成米，便于用欧氏距离做邻域判断。
    coords_m = coords.copy()  # 复制一份坐标数组，避免覆盖原始经纬度。
    coords_m[:, 0] = (coords[:, 0] - mean_lat) * lat_scale  # 第 0 列从纬度值变成相对参考纬度的南北向米数。
    coords_m[:, 1] = (coords[:, 1] - coords[0, 1]) * lon_scale  # 第 1 列从经度值变成相对第一个候选经度的东西向米数。

    # dist_mat[i, j] 表示第 i 个有坐标候选和第 j 个有坐标候选之间的近似米制距离。
    dist_mat = cdist(coords_m, coords_m)  # scipy.spatial.distance.cdist 会计算两个点集之间的成对距离；这里两个输入都是 coords_m，所以得到所有候选两两之间的欧氏距离矩阵，单位近似为米。

    n_spatial = len(spatial_valid_indices)  # 能参与空间投票的候选数量。
    # vote_bonus 与 spatial_valid_indices 一一对应，先只在有坐标候选的局部列表里累计空间奖励。
    vote_bonus = np.zeros(n_spatial)  # 初始化每个可投票候选的空间加分。

    # 位置接近且自身质量较高的候选会互相投票，孤立候选不会得到额外加分。
    for i in range(n_spatial):

        idx_global = spatial_valid_indices[i]  # 当前局部候选 i 在原始候选列表中的下标。
        # 邻居必须在投票半径内，同时排除自身距离 0 的情况。
        neighbor_mask = (dist_mat[i] < voting_radius) & (dist_mat[i] > 1e-3)  # True 表示对应候选是当前候选的有效邻居。
        neighbor_loc_idxs = np.where(neighbor_mask)[0]  # 取出邻居在局部空间候选列表中的下标。

        if len(neighbor_loc_idxs) == 0:
            continue

        current_bonus = 0.0  # 当前候选从邻居那里累计到的空间投票分。
        vote_count = 0  # 已经使用的邻居数量，用来限制最多累加 5 个邻居。

        for n_loc_idx in neighbor_loc_idxs:

            idx_neighbor = spatial_valid_indices[n_loc_idx]  # 将邻居的局部下标转换回原始候选下标。
            dist = dist_mat[i, n_loc_idx]  # 当前候选与该邻居之间的距离，单位近似为米。
            neighbor_quality = final_scores[idx_neighbor]  # 邻居自身的融合质量分数，越高说明越可靠。

            # 低质量邻居即使位置接近也不参与投票，避免一堆失败候选互相抬分。
            if neighbor_quality < 0.3:
                continue

            # 距离越近，邻居投票权重越大；到达 voting_radius 时权重接近 0。
            weight_dist = 1.0 - (dist / voting_radius)

            # 单个邻居的贡献由自身质量和空间距离共同决定。
            vote_val = neighbor_quality * weight_dist

            current_bonus += vote_val  # 累加该邻居对当前候选的空间支持。
            vote_count += 1  # 记录已经纳入投票的有效邻居数量。

            # 限制最多使用前 5 个邻居，避免密集区域候选数量本身压过基础几何质量。
            if vote_count >= 5:
                break

        # 空间投票只是辅助项，最多不超过基础分的一半，避免邻居数量压过几何质量。
        max_bonus = base_scores[idx_global] * 0.5  # 空间加分上限为基础分的一半，避免位置聚集完全压过几何质量。
        vote_bonus[i] = min(current_bonus * 0.2, max_bonus)  # 实际加分取累计投票缩放值和上限中的较小者。

    # 把空间投票加分叠加到最终分数，再选择分数最高的候选。
    for k, idx_global in enumerate(spatial_valid_indices):
        final_scores[idx_global] += vote_bonus[k]  # 把局部空间候选 k 的投票加分写回原始候选下标 idx_global。

    return np.argmax(final_scores)  # 返回最终分数最高的候选下标，供 pos2error 取出最终 BLH 和姿态角。

# def select_best_index_fusion(inliers_list, reproj_error_list, retrieval_score_list,
#                              uncertainty_list, BLH_list,
#                              voting_radius=15.0):
#     """
#     Select the best index only based on the inlier count
#     """
#     n_candidates = len(inliers_list)
#     if n_candidates == 0: return 0

#     inliers = np.array(inliers_list, dtype=np.float32)

#     best_index = np.argmax(inliers)

#     return best_index

def angles_from_pnp_rvec_heading_pitch(rvec):  # 从 PnP 旋转向量中提取 roll、pitch、yaw 姿态角。
    """
    [SCI 改进版] 从 solvePnP 的 rvec 计算欧拉角

    改进点：
    不再单纯使用光轴(Z轴)计算Yaw，而是根据Pitch角度自适应选择参考向量。
    解决了无人机正射(俯视)拍摄时，Z轴垂直向下导致Yaw角计算奇异(Gimbal Lock)的问题。
    """
    # solvePnP 输出的 rvec 描述世界坐标到相机坐标的旋转，先转换成旋转矩阵便于取坐标轴方向。
    R_cw, _ = cv2.Rodrigues(rvec)  # cv2.Rodrigues 用于在旋转向量和旋转矩阵之间转换；这里把 PnP 的 rvec 转成 World -> Camera 旋转矩阵。
    # 转置得到 Camera -> World，这样可以把相机坐标系里的轴向量投到世界坐标系下解释。
    R_wc = R_cw.T  # 相机到世界的旋转矩阵，用于解释相机轴在世界系中的方向。

    # --- A. 计算 Pitch (俯仰角) ---
    # 相机光轴 (+Z) 在世界系下的 Z 分量
    # Camera系: [0, 0, 1] -> World系
    cam_z_w = R_wc @ np.array([0, 0, 1])  # 相机光轴在世界坐标系中的方向。
    # Z分量向下为负，Pitch = asin(z_component)
    # 假设世界坐标系Z轴向上 (UTM习惯)
    pitch_rad = np.arcsin(np.clip(cam_z_w[2], -1.0, 1.0))  # np.clip 先把输入限制到 [-1, 1] 防止反三角函数数值越界，np.arcsin 再由光轴竖直分量计算 pitch，单位是弧度。
    pitch_deg = np.degrees(pitch_rad)  # pitch_rad 转成角度制后的俯仰角。

    # --- B. 计算 Yaw (航向角) ---
    # 关键点：当 Pitch 接近 -90 度(俯视)时，Z轴无法指示方向。
    # 此时使用"图像上方" (Camera -Y) 作为机头指向向量。

    if pitch_deg < -45:
        # Case 1: 俯视/正射模式 (Pitch 接近 -90)
        # OpenCV相机系: Y轴向下，所以"图像上方"是 -Y = [0, -1, 0]
        # 这个向量在俯视时，水平指向机头方向
        ref_vec_c = np.array([0, -1, 0])  # 相机坐标系中的参考方向，这里用图像上方方向代表航向。
    else:
        # Case 2: 平视/斜视模式
        # 虽然此时 Z 轴也可以用，但为了保持与 Gimbal 逻辑一致(机头方向)，
        # 依然建议使用 -Y 轴 (假设云台Yaw跟随无人机Yaw)
        ref_vec_c = np.array([0, -1, 0])  # 相机坐标系中的参考方向，这里用图像上方方向代表航向。

        # 备注：如果你之前的代码平视时Yaw定义不同，可以取消下面这行的注释用回Z轴：
        # ref_vec_c = np.array([0, 0, 1])

    # 将参考向量转到世界系
    ref_vec_w = R_wc @ ref_vec_c  # 参考方向转换到世界坐标系后的向量。

    # 提取东(X)北(Y)分量
    # 假设 World 系: X=East, Y=North (符合 UTM 定义)
    east = ref_vec_w[0]  # 航向参考向量的东向分量。
    north = ref_vec_w[1]  # 航向参考向量的北向分量。

    # 计算 Yaw (北偏东为正: atan2(East, North))
    yaw_deg = np.degrees(np.arctan2(east, north))  # np.arctan2 会根据 east/north 的符号判断完整象限，np.degrees 把弧度转成度，得到北偏东为正的航向角。

    # 强制 Roll = 0 (因为绝大多数无人机照片 Roll 都很小，强制置0可减少噪声)
    roll_deg = 0.0  # 横滚角，这里按工程假设置为 0。

    return np.array([roll_deg, pitch_deg, yaw_deg])  # 返回项目约定顺序的姿态角数组：[roll, pitch, yaw]，单位是度。

def img_name(sensing_path):  # 从图像路径中提取不带扩展名的图像名称。
    # 从完整路径中只取文件名，避免目录名影响后续保存结果的命名。
    file_name_with_ext = os.path.basename(sensing_path)  # 路径中的文件名部分，包含扩展名。
    # 去掉扩展名后返回，常用于把 UAV 图像名作为结果文件前缀。
    file_name_without_ext, _ = os.path.splitext(file_name_with_ext)
    return file_name_without_ext  # 返回不带扩展名的图像名，作为结果文件命名前缀。


def load_data(save_path, *args):  # 从 pickle 文件读取指定字段的中间结果。
    # 读取 save_data 保存的 pickle 字典，通常用于复用中间结果而不是重复跑匹配/检索。
    with open(save_path, 'rb') as file:
        data = pickle.load(file)
    # 只返回调用者显式请求的字段；不存在的字段会被跳过，避免 KeyError 中断流程。
    results = tuple(data[arg] for arg in args if arg in data)

    return results  # 返回查询到的结果集合或指定字段元组，具体含义取决于调用函数。

def save_data(filename, **kwargs):  # 把关键中间结果保存为 pickle 文件，便于调试和复用。
    # 先创建父目录，保证保存中间结果时不会因为目录不存在失败。
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    # kwargs 本身就是字段名到数据的映射，直接作为 pickle 内容保存。
    data = kwargs
    with open(filename, 'wb') as file:
        pickle.dump(data, file)


def get_jpg_files(folder_path):  # 扫描文件夹并返回其中的 JPG 图像路径列表。
    # 输入路径不存在时直接返回空列表，让上游可以按“没有图片”处理，而不是抛异常。
    if not os.path.exists(folder_path):
        print("Path does not exist. Please check your input!")
        return []  # 返回空列表表示没有可用数据或文件。

    # 这个函数只扫描文件夹；如果传入的是单个文件路径，也返回空列表。
    if not os.path.isdir(folder_path):
        print("The input is a file path, not a folder path!")
        return []  # 返回空列表表示没有可用数据或文件。

    # 数据集里的图像扩展名使用大写 JPG，这里只收集这一类 UAV 查询图。
    jpg_files = glob.glob(os.path.join(folder_path, '*.JPG'))

    return jpg_files  # 返回当前文件夹下匹配到的 JPG 图像路径列表。


def copy_image(src_path, dest_path, new_name):  # 复制图像到指定目录并改用新文件名。
    # 目标路径由保存目录和新文件名组成，用于把原图复制到实验结果目录。
    dest_file_path = os.path.join(dest_path, new_name)  # 复制图像时的目标完整路径。
    # copy2 会尽量保留原文件的元数据，比如修改时间，便于之后追溯原始样本。
    shutil.copy2(src_path, dest_file_path)


def view_center(region, config, truePos, initialX, initialY, ref_resolution, reverseMatRotation):  # 估计 UAV 图像视场中心在参考图中的像素坐标。
    '''根据无人机姿态和高度，估计 UAV 图像视场中心在参考图上的像素坐标。'''
    # truePos 里的 pitch/yaw 是机体/相机姿态角，这里转成弧度并按当前坐标约定取负号。
    pitch = -truePos['pitch'] / 180 * np.pi  # pitch 角转成弧度后的值，用于视场中心投影计算。
    yaw = -truePos['yaw'] / 180 * np.pi  # yaw 角转成弧度后的值，用于视场中心偏移方向计算。
    # 先把真实经纬度转换到 UTM 平面坐标，后续才能用米制高度和水平偏移计算视场中心。
    utm_x, utm_y = deg2utm(region, config, truePos['lon'], truePos['lat'])
    # 当相机不是严格正下视时，图像中心在地面上的投影会相对 UAV 垂足发生水平偏移。
    delta_y = truePos['rel_height'] / np.tan(pitch) * np.cos(yaw)  # 视场中心相对无人机垂足的 UTM Y 偏移，单位是米。
    delta_x = -truePos['rel_height'] / np.tan(pitch) * np.sin(yaw)  # 视场中心相对无人机垂足的 UTM X 偏移，单位是米。
    # UTM_X_c/UTM_Y_c 是估计出来的视场中心地面坐标，而不是无人机自身坐标。
    UTM_Y_c = utm_y + delta_y  # 估计视场中心的 UTM Y 坐标。
    UTM_X_c = utm_x + delta_x  # 估计视场中心的 UTM X 坐标。
    # 参考图像素列由 X 坐标递增得到，像素行由 initialY 向下递增，所以 Y 方向要反过来。
    x_center0 = int((UTM_X_c - initialX) / ref_resolution)  # 未旋转参考图中视场中心的列坐标。
    y_center0 = int((initialY - UTM_Y_c) / ref_resolution)  # 未旋转参考图中视场中心的行坐标。
    # 齐次坐标形式方便应用旋转矩阵，把原始参考图坐标映射到旋转后的参考图坐标。
    refCoordinate=np.array([x_center0, y_center0, 1])  # 视场中心齐次像素坐标，用于仿射变换。

    if reverseMatRotation is not None:
        # 如果上游为了姿态先验旋转了参考图，这里要把中心点同步变换到旋转后的图像坐标系。
        refCoordinate2 = refCoordinate @ reverseMatRotation.T
        x_center, y_center = refCoordinate2[0], refCoordinate2[1]
    else:
        # 没有旋转参考图时，直接使用原始参考图坐标。
        x_center, y_center = x_center0, y_center0

    return x_center, y_center  # 返回视场中心在参考图中的列、行像素坐标。

def crop_geo_images_with_offset(region, config, opt, truePos, ref_map_full, dsm_map_full):  # 按 UAV 粗位置裁剪参考图和 DSM，并同步更新局部坐标配置。
    """
    根据无人机位置，添加随机偏移，裁剪出4平方公里的搜索区域（2km x 2km）。
    同时更新用于后续计算的config参数（原点坐标等）。
    """
    Ref_type = opt.Ref_type  # 参考图类型，例如 HIGH，用于拼接区域配置键。

    # 1. 获取原始大图参数
    # initialX/initialY 表示参考图左上角对应的 UTM 坐标，是像素坐标和真实地理坐标互转的锚点。
    orig_initialX = config[f'{region}_{Ref_type}_REF_initialX']  # 原始参考图左上角 UTM X 坐标。
    orig_initialY = config[f'{region}_{Ref_type}_REF_initialY']  # 原始参考图左上角 UTM Y 坐标。
    # ref_res 和 dsm_res 分别是卫星图和 DSM 的米/像素分辨率，二者通常不完全相同。
    ref_res = config[f'{region}_{Ref_type}_REF_resolution']  # 参考图分辨率，单位是米/像素。
    dsm_res = config[f'{region}_{Ref_type}_DSM_resolution']  # DSM 分辨率，单位是米/像素。

    # 原始的对齐坐标 (Pixel coordinates used for alignment)
    # REF_COORDINATE 与 DSM_COORDINATE 是两幅图中同一个地理锚点的像素位置，用于保持裁剪后仍然对齐。
    orig_ref_coor = config[f'{region}_{Ref_type}_REF_COORDINATE']  # 参考图中的原始对齐锚点像素坐标。
    orig_dsm_coor = config[f'{region}_{Ref_type}_DSM_COORDINATE']  # DSM 中的原始对齐锚点像素坐标。

    # 2. 计算无人机当前的UTM坐标
    # 先将真值经纬度转为 UTM，后面随机偏移和裁剪框大小都以米为单位定义。
    uav_utm_x, uav_utm_y = deg2utm(region, config, truePos['lon'], truePos['lat'])

    # 3. 设定裁剪参数
    crop_size_m = opt.crop_size_m  # 裁剪区域边长1000米 (1平方公里)
    # half_size 用于从裁剪中心反推左上角和右下角位置。
    half_size = crop_size_m / 2.0  # 裁剪窗口半边长，单位是米。

    # 4. 生成随机偏移 (模拟定位误差)
    # 偏移范围设定为 ±280米。
    # 这里的偏移让检索区域不总是以真值为中心，更接近实际粗定位存在误差的场景。
    offset_x = random.uniform(-120, 120) # [-280, 280]
    offset_y = random.uniform(-120, 120) # [-280, 280]

    # 5. 计算裁剪框中心的UTM坐标
    center_crop_x = uav_utm_x + offset_x  # 裁剪窗口中心的 UTM X 坐标。
    center_crop_y = uav_utm_y + offset_y  # 裁剪窗口中心的 UTM Y 坐标。

    # 6. 计算裁剪框 左上角 (Top-Left) 的 UTM 坐标
    # 注意：UTM坐标系中，Y轴向上为正。但像素坐标系通常Y轴向下。
    # 因此左上角的 Y 坐标是中心点加 half_size，而不是减 half_size。
    tl_crop_utm_x = center_crop_x - half_size  # 裁剪窗口左上角 UTM X 坐标。
    tl_crop_utm_y = center_crop_y + half_size  # 裁剪窗口左上角 UTM Y 坐标。

    # 7. 计算裁剪框在 Ref Map (卫星图) 上的像素范围
    # 列号由 UTM_X 与左上角 X 的差除以分辨率得到。
    ref_col_start = int((tl_crop_utm_x - orig_initialX) / ref_res)  # 参考图裁剪窗口左边界列号。
    # 行号由左上角 Y 减 UTM_Y 得到，因为图像行向下增长而 UTM_Y 向北增长。
    ref_row_start = int((orig_initialY - tl_crop_utm_y) / ref_res)  # 参考图裁剪窗口上边界行号。

    # 米制裁剪边长转换成参考图上的像素宽高。
    ref_w_pixel = int(crop_size_m / ref_res)  # 裁剪窗口在参考图上的宽度，单位像素。
    ref_h_pixel = int(crop_size_m / ref_res)  # 裁剪窗口在参考图上的高度，单位像素。

    ref_col_end = ref_col_start + ref_w_pixel  # 参考图裁剪窗口右边界列号。
    ref_row_end = ref_row_start + ref_h_pixel  # 参考图裁剪窗口下边界行号。

    # 边界检查 (Ref Map)
    h_ref, w_ref = ref_map_full.shape[:2]
    # 裁剪框超出原图时进行截断，保证 numpy 切片不会越界。
    ref_col_start = max(0, ref_col_start)  # 参考图裁剪窗口左边界列号。
    ref_row_start = max(0, ref_row_start)  # 参考图裁剪窗口上边界行号。
    ref_col_end = min(w_ref, ref_col_end)  # 参考图裁剪窗口右边界列号。
    ref_row_end = min(h_ref, ref_row_end)  # 参考图裁剪窗口下边界行号。

    # 执行裁剪 Ref Map
    # 注意 numpy 图像索引顺序是 [row, col]，所以这里先用 row 范围，再用 col 范围。
    ref_crop = ref_map_full[ref_row_start:ref_row_end, ref_col_start:ref_col_end]  # 裁剪出的局部参考图。

    # 8. 计算裁剪框在 DSM Map 上的像素范围
    # 既然代码用 match2pos 里的 dsm_offset 修正，我们按照比例裁剪即可。
    # scale_factor 把参考图像素位移换算成 DSM 像素位移。
    scale_factor = ref_res / dsm_res  # 参考图像素到 DSM 像素的比例因子。

    # 利用两幅图的共同锚点，把参考图裁剪起点映射到 DSM 的裁剪起点。
    dsm_col_start = int(orig_dsm_coor[0] + (ref_col_start - orig_ref_coor[0]) * scale_factor)  # DSM 裁剪窗口左边界列号。
    dsm_row_start = int(orig_dsm_coor[1] + (ref_row_start - orig_ref_coor[1]) * scale_factor)  # DSM 裁剪窗口上边界行号。

    # DSM 分辨率不同，所以裁剪宽高也要按比例换算。
    dsm_w_pixel = int(ref_w_pixel * scale_factor)  # 裁剪窗口在 DSM 上的宽度，单位像素。
    dsm_h_pixel = int(ref_h_pixel * scale_factor)  # 裁剪窗口在 DSM 上的高度，单位像素。

    dsm_col_end = dsm_col_start + dsm_w_pixel  # DSM 裁剪窗口右边界列号。
    dsm_row_end = dsm_row_start + dsm_h_pixel  # DSM 裁剪窗口下边界行号。

    # 边界检查 (DSM Map)
    h_dsm, w_dsm = dsm_map_full.shape[:2]
    # DSM 裁剪同样做边界截断，避免参考图可裁但 DSM 超出范围。
    dsm_col_start = max(0, dsm_col_start)  # DSM 裁剪窗口左边界列号。
    dsm_row_start = max(0, dsm_row_start)  # DSM 裁剪窗口上边界行号。
    dsm_col_end = min(w_dsm, dsm_col_end)  # DSM 裁剪窗口右边界列号。
    dsm_row_end = min(h_dsm, dsm_row_end)  # DSM 裁剪窗口下边界行号。

    dsm_crop = dsm_map_full[dsm_row_start:dsm_row_end, dsm_col_start:dsm_col_end]  # 裁剪出的局部 DSM 高程图。

    # 9. 更新 Config 参数 (至关重要!)
    # 下游函数会继续使用 config 做像素到 UTM 的转换，所以裁剪后必须更新局部图的原点和锚点。
    new_config = config.copy()  # 裁剪后更新出的局部配置副本。

    # 更新 Ref 的起始 UTM 坐标
    # 局部参考图左上角相对原图移动了 ref_col_start/ref_row_start 个像素，因此 UTM 原点也要同步平移。
    new_ref_initialX = orig_initialX + ref_col_start * ref_res  # 局部参考图左上角的新 UTM X 坐标。
    new_ref_initialY = orig_initialY - ref_row_start * ref_res  # 局部参考图左上角的新 UTM Y 坐标。

    new_config[f'{region}_{Ref_type}_REF_initialX'] = new_ref_initialX  # 把更新后的局部坐标参数写回配置，保证下游坐标转换使用裁剪后的坐标系。
    new_config[f'{region}_{Ref_type}_REF_initialY'] = new_ref_initialY  # 把更新后的局部坐标参数写回配置，保证下游坐标转换使用裁剪后的坐标系。

    # 更新对齐坐标 (COORDINATE) 同名点在锚框外面，因此为负数
    # 裁剪后同一个锚点在局部图中的像素坐标，要减去裁剪窗口左上角在原图中的像素偏移。
    new_ref_coor = [orig_ref_coor[0] - ref_col_start, orig_ref_coor[1] - ref_row_start]  # 裁剪后参考图中的对齐锚点坐标。
    new_dsm_coor = [orig_dsm_coor[0] - dsm_col_start, orig_dsm_coor[1] - dsm_row_start]  # 裁剪后 DSM 中的对齐锚点坐标。

    new_config[f'{region}_{Ref_type}_REF_COORDINATE'] = new_ref_coor  # 把更新后的局部坐标参数写回配置，保证下游坐标转换使用裁剪后的坐标系。
    new_config[f'{region}_{Ref_type}_DSM_COORDINATE'] = new_dsm_coor  # 把更新后的局部坐标参数写回配置，保证下游坐标转换使用裁剪后的坐标系。

    return ref_crop, dsm_crop, new_config  # 返回裁剪后的参考图、裁剪后的 DSM，以及同步更新后的局部配置。

def filter_matches_spatial_grid(pts_uav, pts_ref, confidences, img_shape, grid_size=8, base_quota=3):  # 按图像网格均衡匹配点分布，减少局部过密匹配。
    """
    [SCI 创新版] 基于纹理分布的自适应网格过滤 (Texture-Aware Adaptive Spatial Filtering)

    创新点：不强制每个网格保留固定数量的点，而是根据该网格内的点密度动态分配配额。
    特征丰富的区域自动获得更多保留名额，特征稀疏区域自动减少。
    """
    if len(pts_uav) == 0:
        return pts_uav, pts_ref, confidences  # 返回未被当前筛选器修改的匹配点和置信度。

    # img_shape 来自 UAV 图像，网格过滤按 UAV 图像上的匹配点分布来控制空间均衡。
    H, W = img_shape[:2]
    # 每个网格单元的高宽，后面用匹配点坐标除以单元尺寸得到所属格子。
    cell_h = H / grid_size
    cell_w = W / grid_size

    # 1. 将点分配到网格中
    grid_buckets = {} # key: (r, c), value: list of (index, confidence)

    for i, (u, v) in enumerate(pts_uav):
        # pts_uav 中每个点是图像坐标 (x, y)，对应列 u 和行 v。
        c = int(u / cell_w)
        r = int(v / cell_h)
        # 边缘点可能因为取整落到 grid_size，clip 回合法格子范围。
        r = min(max(r, 0), grid_size - 1)
        c = min(max(c, 0), grid_size - 1)

        if (r, c) not in grid_buckets:
            grid_buckets[(r, c)] = []
        grid_buckets[(r, c)].append((i, confidences[i]))

    keep_indices = []

    # 2. [自适应策略] 计算动态配额
    # 简单的策略：如果一个格子里原本匹配到的点非常多，说明这里纹理好，应该多留点。
    # 如果原本就只有 1-2 个点，说明这里大概率是弱纹理，应该少留。

    for (r, c), items in grid_buckets.items():
        # 按置信度降序排列
        items.sort(key=lambda x: x[1], reverse=True)

        # 当前格子的候选点数量决定这个格子最多能保留多少点。
        n_candidates = len(items)

        # 动态配额公式：
        # 基础配额 + 奖励配额 (对数增长，防止聚堆)
        # 例子：如果格子里有 50 个候选点，extra ≈ log2(50) ≈ 5，总共留 3+5=8 个
        # 如果格子里只有 2 个候选点，extra ≈ 1，总共留 2 个（取最小值）
        extra_quota = int(np.log2(n_candidates + 1))
        dynamic_limit = base_quota + extra_quota

        # 还要设置一个绝对上限，防止某个点太密集
        dynamic_limit = min(dynamic_limit, base_quota * 3)

        # 取前 dynamic_limit 个
        selected = items[:dynamic_limit]
        for idx, _ in selected:
            # keep_indices 保存原数组下标，返回时三组数组必须用同一组下标切片，保持点对和置信度一一对应。
            keep_indices.append(idx)

    keep_indices = np.array(keep_indices)

    return pts_uav[keep_indices], pts_ref[keep_indices], confidences[keep_indices]  # 返回按网格均衡筛选后的 UAV 点、参考图点和置信度。


# =========================================================================
# [核心函数 1] 计算局部标准差图 (保持不变，速度快)
# =========================================================================
def compute_local_saliency_map(img, w_size=15):  # 计算局部纹理显著性图，用于判断匹配点是否落在有纹理区域。
    """
    计算局部纹理显著性图 (Local Standard Deviation)。
    Args:
        img: 输入图像 (BGR 或 Gray)
        w_size: 局部窗口大小
    """
    if len(img.shape) == 3:
        # 局部纹理显著性只依赖灰度变化，彩色图先转成灰度图。
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # 归一化到 0-1 浮点范围，避免 uint8 平方时溢出，也让不同图像的统计量尺度一致。
    img_f = gray.astype(np.float32) / 255.0

    # 利用积分图原理计算局部标准差: Var(X) = E[X^2] - (E[X])^2
    mean = cv2.boxFilter(img_f, -1, (w_size, w_size), normalize=True)  # cv2.boxFilter 计算滑动窗口均值，这里得到每个像素邻域内的平均灰度。
    sqr_mean = cv2.boxFilter(img_f**2, -1, (w_size, w_size), normalize=True)  # 对灰度平方再做窗口均值，配合 mean 用公式 E[X^2]-E[X]^2 计算方差。

    variance = np.abs(sqr_mean - mean**2)
    # 标准差越大说明局部纹理越丰富，越适合作为稳定匹配点。
    std_dev = np.sqrt(variance)

    # 归一化到 0-1
    saliency_map = cv2.normalize(std_dev, None, 0, 1, cv2.NORM_MINMAX)  # cv2.normalize 用 min-max 方式把标准差图缩放到 0-1，便于作为纹理显著性分数。
    return saliency_map  # 返回 0-1 范围的局部纹理显著性图。

# =========================================================================
# [核心函数 2] 带回退机制的筛选器
# =========================================================================
def filter_by_joint_saliency(uav_img, ref_img, pts_uav, pts_ref, confidences,  # 根据 UAV 和参考图两侧纹理显著性筛选匹配点。
                             alpha=0.5, min_samples=15):
    """
    [SCI 改进版 + 回退保护]
    基于局部自适应纹理的筛选，若剩余点过少，则触发回退机制。

    Args:
        min_samples: 最少保留点数。如果严格筛选后少于此数，触发回退。
    """
    if len(pts_uav) == 0:
        return pts_uav, pts_ref, confidences  # 返回未被当前筛选器修改的匹配点和置信度。

    # 1. 计算局部显著性图
    # 分别在 UAV 图和参考图上计算纹理强度，正确匹配应该在两边都落在相对有纹理的位置。
    s_map_u = compute_local_saliency_map(uav_img, w_size=15)
    s_map_r = compute_local_saliency_map(ref_img, w_size=15)

    # 记录显著性图尺寸，后面读取点位置显著性时要做边界裁剪。
    h_u, w_u = s_map_u.shape
    h_r, w_r = s_map_r.shape

    new_confidences = []
    strict_indices = [] # 严格模式下保留的索引
    all_joint_scores = [] # 记录所有点的纹理分，供回退使用

    # 2. 计算基底噪声水平 (用于严格筛选)
    # 使用平均显著性的 0.5 倍作为底噪门槛，低于该门槛的位置通常纹理太弱。
    noise_floor_u = np.mean(s_map_u) * 0.5
    noise_floor_r = np.mean(s_map_r) * 0.5

    for i in range(len(pts_uav)):
        # 匹配点是浮点图像坐标，读取显著性图时需要转为整数像素索引。
        xu, yu = int(pts_uav[i][0]), int(pts_uav[i][1])
        xr, yr = int(pts_ref[i][0]), int(pts_ref[i][1])

        # 边界保护
        xu, yu = np.clip(xu, 0, w_u - 1), np.clip(yu, 0, h_u - 1)
        xr, yr = np.clip(xr, 0, w_r - 1), np.clip(yr, 0, h_r - 1)

        val_u = s_map_u[yu, xu]
        val_r = s_map_r[yr, xr]

        # 计算联合纹理分 (Joint Texture Score)
        # joint_score = np.sqrt(val_u * val_r)
        # 这里让较强一侧占 0.8、较弱一侧占 0.2，避免其中一侧纹理略弱时把点完全压低。
        joint_score = max(val_u, val_r) * 0.8 + min(val_u, val_r) * 0.2
        all_joint_scores.append(joint_score)

        # 融合后的新置信度 (原始分 * 纹理加成)
        boosted_conf = confidences[i] * (1 + alpha * joint_score)
        # new_confidences.append(boosted_conf)
        new_confidences.append(confidences[i])

        # === 严格筛选逻辑 ===
        # 只有显著高于底噪才通过
        if val_u > noise_floor_u and val_r > noise_floor_r:
            # 同一个匹配点必须在 UAV 和参考图两侧都具有足够纹理，才进入严格保留集合。
            strict_indices.append(i)

    new_confidences = np.array(new_confidences)
    strict_indices = np.array(strict_indices)

    # =============================================================
    # [核心逻辑] 回退检查 (Fallback Check)
    # =============================================================

    # 情况 A: 严格筛选后的点足够多 -> 使用严格筛选结果
    # if len(strict_indices) >= min_samples:
    #     return pts_uav[strict_indices], pts_ref[strict_indices], new_confidences[strict_indices]

    # # 情况 B: 点不够 -> 触发回退机制 (Soft Fallback)
    # else:
    #     # print(f"[Warning] Saliency filter too strict ({len(strict_indices)} left). Triggering Fallback...")

    #     # 策略：不要直接丢弃，而是根据 (原始置信度 * 纹理分) 进行综合排序
    #     # 强制保留前 K 个点 (K = min_samples * 1.5, 稍微多留点给 PnP RANSAC 筛)
    #     fallback_k = min(len(pts_uav), int(min_samples * 2))

    #     # 获取排序索引 (从大到小)
    #     sorted_indices = np.argsort(new_confidences)[::-1]
    #     top_k_indices = sorted_indices[:fallback_k]
    #     print(1)
    #     return pts_uav[top_k_indices], pts_ref[top_k_indices], new_confidences[top_k_indices]
    if len(strict_indices) == 0:
        # 如果严格筛选后没有点，回退到保留所有点
        return pts_uav, pts_ref, new_confidences  # 严格筛选没有保留点时，回退返回全部匹配点和更新后的置信度。

    # 严格筛选至少保留了部分点时，只返回这些纹理更可靠的匹配。
    return pts_uav[strict_indices], pts_ref[strict_indices], new_confidences[strict_indices]  # 返回两侧纹理都足够明显的匹配点子集。

# =========================================================================
# [创新核心 1] 基于 Voronoi 的自适应密度均衡 (Adaptive Density Equalization)
# =========================================================================
def filter_matches_voronoi_density(pts_uav, pts_ref, confidences, img_shape, keep_ratio=0.75):  # 用 Voronoi 单元面积识别并抑制过密匹配点。
    """
    利用 Voronoi 图的单元面积来判断特征点的局部密度。
    面积越小 -> 密度越大 -> 可能是树叶/噪点聚类 -> 降权或剔除。
    """
    n_points = len(pts_uav)
    if n_points < 10:
        # 点太少时再做密度过滤容易误删关键匹配，直接保留原始匹配。
        return pts_uav, pts_ref, confidences  # 返回未被当前筛选器修改的匹配点和置信度。

    # 1. 辅助函数：计算多边形面积
    def polygon_area(corners):  # 用多边形顶点计算 Voronoi 单元面积。
        # 使用鞋带公式计算 Voronoi 单元的多边形面积。
        n = len(corners)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += corners[i][0] * corners[j][1]
            area -= corners[j][0] * corners[i][1]
        return abs(area) / 2.0  # 返回多边形面积的绝对值，避免顶点顺序导致面积符号变化。

    # 2. 构建 Voronoi 图
    # 为了防止边界点产生无限大的区域，我们在图像四周添加 4 个虚拟辅助点
    h, w = img_shape[:2]
    # 虚拟点放在图像外侧较远处，使真实边界点也能获得有限的 Voronoi 区域估计。
    boundary_points = np.array([[-w, -h], [2*w, -h], [2*w, 2*h], [-w, 2*h]])
    points_all = np.vstack([pts_uav, boundary_points])

    try:
        vor = Voronoi(points_all)  # scipy.spatial.Voronoi 根据点集生成 Voronoi 图，用每个点的区域面积衡量局部匹配密度。
    except Exception:
        # 共线或退化情况
        # Voronoi 构建失败通常说明点分布退化，此时不做过滤比强行筛选更稳。
        return pts_uav, pts_ref, confidences  # 返回未被当前筛选器修改的匹配点和置信度。

    # 3. 计算每个特征点的 Voronoi 单元面积
    areas = []
    # 前 n_points 个点是我们关心的真实点
    for i in range(n_points):
        region_index = vor.point_region[i]
        region_indices = vor.regions[region_index]

        # 如果包含 -1，说明是无限区域（通常在边界），给一个较大的默认值
        if -1 in region_indices or len(region_indices) == 0:
            areas.append(np.inf)
        else:
            # vor.vertices 保存所有 Voronoi 顶点，通过 region_indices 取出当前点的多边形顶点。
            vertices = vor.vertices[region_indices]
            areas.append(polygon_area(vertices))

    areas = np.array(areas)

    # 4. 密度均衡策略
    # 将 Inf 替换为当前最大的有限面积，以免干扰统计
    finite_areas = areas[np.isfinite(areas)]
    # 如果所有区域都是无限区域，说明点分布不足以估计密度，直接返回原始匹配。
    if len(finite_areas) == 0: return pts_uav, pts_ref, confidences

    max_area = np.max(finite_areas)
    # 无限区域用略大于最大有限面积的值代替，表示边界点较稀疏但不让 inf 破坏归一化。
    areas[np.isinf(areas)] = max_area * 1.1

    # 策略 A：概率保留 (Soft) - 面积越小(越挤)，保留概率越低
    # 这种方法比较优雅，不是硬阈值
    # median_area = np.median(areas)
    # prob = 1.0 - np.exp(-areas / (median_area * 0.5)) # Sigmoid-like
    # mask = np.random.rand(n_points) < prob

    # 策略 B：硬阈值剔除 (Hard) - 直接砍掉最挤的 Top X%
    # 更加稳定，适合工程复现
    threshold = np.percentile(areas, (1 - keep_ratio) * 100) # 比如丢弃面积最小的 25%

    # [创新点结合]：不仅看密度，结合置信度。
    # 如果一个点很挤(area小)，但置信度(confidence)极高，也可以网开一面。
    # Score = Norm(Area) + Norm(Confidence)
    norm_area = areas / max_area
    norm_conf = confidences / (np.max(confidences) + 1e-6)

    # 综合得分：密度分布权重 0.6，原始置信度 0.4
    joint_score = 0.6 * norm_area + 0.4 * norm_conf

    # 取前 keep_ratio 的点
    k = int(n_points * keep_ratio)
    # joint_score 越大代表该点既不处于过密区域，又有较高匹配置信度。
    top_k_idx = np.argsort(joint_score)[::-1][:k]

    return pts_uav[top_k_idx], pts_ref[top_k_idx], confidences[top_k_idx]  # 返回综合密度和置信度排序后的前 keep_ratio 匹配点。


# =========================================================================
# [创新核心 2] 基于 Delaunay 的拓扑一致性过滤 (Topo-Filter)
# =========================================================================
def filter_matches_delaunay_topology(pts_uav, pts_ref, confidences, area_ratio_threshold=0.3):  # 用 Delaunay 三角形面积比例检查匹配点拓扑一致性。
    """
    Topo-Filter: 利用 Delaunay 三角剖分检查拓扑一致性。
    假设：无人机图和卫星图之间近似为相似变换（旋转+缩放）。
    对于正确的匹配点，其构成的三角形在两张图上的【面积比】应该接近全局尺度的平方，是一个常数。
    如果某个三角形的面积比异常，说明其顶点中有误匹配。
    """
    n_points = len(pts_uav)
    if n_points < 6: # 点太少构不成足够的三角形
        return pts_uav, pts_ref, confidences  # 返回未被当前筛选器修改的匹配点和置信度。

    # 1. 在 UAV 图像上构建 Delaunay 三角网
    try:
        tri = Delaunay(pts_uav)  # scipy.spatial.Delaunay 根据 UAV 匹配点生成三角剖分，用三角形拓扑检查匹配几何一致性。
    except Exception:
        # 点共线或重复时三角剖分可能失败，此时保持原始匹配点。
        return pts_uav, pts_ref, confidences  # 返回未被当前筛选器修改的匹配点和置信度。

    simplices = tri.simplices # (N_tri, 3) 索引

    # 2. 向量化计算三角形面积
    def calc_tri_areas(pts, indices):  # 批量计算三角形面积，用于拓扑一致性判断。
        # 顶点坐标
        # indices 的每一行是一个三角形的三个点下标，p1/p2/p3 分别取出所有三角形的三个顶点。
        p1 = pts[indices[:, 0]]
        p2 = pts[indices[:, 1]]
        p3 = pts[indices[:, 2]]
        # 叉乘计算面积: 0.5 * |x1(y2-y3) + x2(y3-y1) + x3(y1-y2)|
        return 0.5 * np.abs(p1[:,0]*(p2[:,1]-p3[:,1]) +  # 返回每个三角形的面积数组，用于比较两图三角形面积比例。
                            p2[:,0]*(p3[:,1]-p1[:,1]) +
                            p3[:,0]*(p1[:,1]-p2[:,1]))

    area_uav = calc_tri_areas(pts_uav, simplices)
    area_ref = calc_tri_areas(pts_ref, simplices) # 使用相同的索引在 ref 上计算

    # 3. 计算比例一致性
    # 避免除以 0
    # 面积接近 0 的三角形几何上退化，面积比会非常不稳定，因此从一致性估计中排除。
    valid_mask = (area_uav > 1e-4) & (area_ref > 1e-4)
    if np.sum(valid_mask) == 0:
        return pts_uav, pts_ref, confidences  # 返回未被当前筛选器修改的匹配点和置信度。

    # 对同一组三角形，ref 面积 / uav 面积应围绕全局尺度平方附近波动。
    ratios = area_ref[valid_mask] / area_uav[valid_mask]

    # 核心假设：正确匹配的三角形，其面积缩放比例应该聚集在真实值附近
    # 使用中位数作为 Robust Estimate
    median_ratio = np.median(ratios)

    # 计算每个三角形的偏差程度
    # ratio_diff 是相对偏差，避免绝对面积比例过大或过小时阈值不可比。
    ratio_diff = np.abs(ratios - median_ratio) / median_ratio

    # 4. 投票剔除机制 (Voting Mechanism)
    # 如果一个三角形是“坏”的（比例异常），它的三个顶点都投一票“坏票”。
    # 如果一个点积累了太多的坏票，它就是误匹配。

    point_bad_votes = np.zeros(n_points)
    point_total_votes = np.zeros(n_points)

    # 找出异常三角形的索引 (在 valid_mask 中的索引)
    bad_tri_local_indices = np.where(ratio_diff > area_ratio_threshold)[0]

    # 映射回原始 simplices 的索引
    valid_indices = np.where(valid_mask)[0]
    bad_tri_indices = valid_indices[bad_tri_local_indices]

    # 统计投票
    # 所有参与了三角形构建的点，分母+1
    for tri_idx in valid_indices:
        pts_idx = simplices[tri_idx]
        point_total_votes[pts_idx] += 1

    # 只有异常三角形的点，分子+1
    for tri_idx in bad_tri_indices:
        pts_idx = simplices[tri_idx]
        point_bad_votes[pts_idx] += 1

    # 5. 计算坏点率
    # 避免分母为0
    with np.errstate(divide='ignore', invalid='ignore'):
        bad_rate = point_bad_votes / (point_total_votes + 1e-6)

    # 剔除坏点率超过 50% 的点 (即它参与的三角形大部分都变形了)
    # 同时保留那些没参与三角剖分的孤立点（虽然Delaunay通常覆盖凸包内所有点，但为了安全）
    keep_mask = (bad_rate < 0.5) | (point_total_votes == 0)

    # 兜底：如果剔除太多，适当放宽
    if np.sum(keep_mask) < 8:
        # 回退策略：只剔除最差的 top 10%
        # 这样即使全局几何假设不完全成立，也不会把 PnP 所需的匹配点全部删掉。
        top_bad_indices = np.argsort(bad_rate)[::-1][:int(n_points*0.1)]
        keep_mask = np.ones(n_points, dtype=bool)
        keep_mask[top_bad_indices] = False

    return pts_uav[keep_mask], pts_ref[keep_mask], confidences[keep_mask]  # 返回通过 Delaunay 拓扑一致性投票的匹配点。

def filter_matches_geometric_consistency(pts_uav, pts_ref, confidences, tolerance_scale=0.3, tolerance_angle=15):  # 从缩放和方向两方面过滤几何不一致匹配点。
    """
    [几何一致性过滤 - 增强版]
    同时检查：
    1. 缩放一致性 (Scale Consistency): 点对距离比值是否一致
    2. 方向一致性 (Direction Consistency): 向量角度是否一致

    Args:
        tolerance_scale: 缩放容差 (0.3 表示允许 ±30% 误差)
        tolerance_angle: 角度容差 (度)，建议 10~15 度
    """
    n = len(pts_uav)
    if n < 4:
        # 少于 4 个点时无法稳定估计全局缩放和旋转趋势，保持原始匹配。
        return pts_uav, pts_ref, confidences  # 返回未被当前筛选器修改的匹配点和置信度。

    # 1. 计算几何中心 (Centroid)
    # 使用加权中心可能更准，这里用几何中心即可
    center_uav = np.mean(pts_uav, axis=0)
    center_ref = np.mean(pts_ref, axis=0)

    # 2. 计算每个点相对于中心的向量 (Vector)
    vec_uav = pts_uav - center_uav # (N, 2)
    vec_ref = pts_ref - center_ref # (N, 2)

    # --- A. 缩放检查 (Scale Check) ---
    # 每个匹配点到中心的距离用于估计局部尺度，距离加 1e-6 避免除零。
    dist_uav = np.linalg.norm(vec_uav, axis=1) + 1e-6
    dist_ref = np.linalg.norm(vec_ref, axis=1) + 1e-6

    # ratios 表示每个点相对中心距离在两图之间的缩放比例。
    ratios = dist_ref / dist_uav
    # 中位数比均值更抗误匹配，因此用它代表全局尺度。
    median_ratio = np.median(ratios)

    scale_mask = (  # 保留距离比例接近全局尺度中位数的点。
        (ratios >= median_ratio * (1 - tolerance_scale)) &
        (ratios <= median_ratio * (1 + tolerance_scale))
    )

    # --- B. 方向检查 (Direction Check) ---
    # 计算每个向量的角度 (弧度 -pi ~ pi)
    ang_uav = np.arctan2(vec_uav[:, 1], vec_uav[:, 0])
    ang_ref = np.arctan2(vec_ref[:, 1], vec_ref[:, 0])

    # 计算角度差 (Ref - UAV)
    # 注意：如果两图有旋转，这个差值应该是一个常数 (Rotation Angle)
    # 我们取中位数作为估计的全局旋转角
    delta_ang = ang_ref - ang_uav

    # 角度归一化到 -pi ~ pi
    delta_ang = (delta_ang + np.pi) % (2 * np.pi) - np.pi

    # 估计全局旋转偏差 (Global Rotation Bias)
    global_rot = np.median(delta_ang)

    # 计算每个点的角度偏差
    ang_err = np.abs(delta_ang - global_rot)
    # 再次归一化 (处理跨越 180/-180 度的情况)
    ang_err = (ang_err + np.pi) % (2 * np.pi) - np.pi
    ang_err = np.abs(ang_err)

    # 转换为角度制比较
    limit_rad = np.deg2rad(tolerance_angle)
    dir_mask = ang_err < limit_rad

    # 3. 综合掩码 (同时满足缩放和方向约束)
    # 注意：距离太近的点方向计算不稳定，直接视为通过方向检查
    dist_threshold = 10.0 # 像素
    valid_dist = dist_uav > dist_threshold

    # 对于距离中心太近的点，不做方向检查（避免噪点），只看缩放
    final_mask = scale_mask & (dir_mask | (~valid_dist))

    return pts_uav[final_mask], pts_ref[final_mask], confidences[final_mask]  # 返回同时通过缩放一致性和方向一致性检查的匹配点。


def Match2Pos_all(opt, region, config, uav_img0, finescale, K, ref_image, dsm_image, refLocY_list, refLocX_list,  # 对检索候选逐一做图像匹配、DSM 取高程和 PnP 位姿估计。
                  cut_H_list, cut_W_list,
                  save_path, method_dict, matRotation, retrieval_scores=None, prior_pitch=None):

    '''This function first matches drone image and the reference images
    and then use the dsm data to solve pnp problem to get the drone position.'''
    # matching_method 决定调用哪个匹配器，matching_model 是初始化后可直接推理的模型实例。
    Model_name = method_dict['matching_method']
    matching_model = method_dict['matching_model']

    if opt.pose_priori == 'yp':
        # 如果参考图曾根据 yaw/pitch 先验做过仿射旋转，匹配点需要通过逆矩阵回到原始参考图坐标。
        reverseMatRotation = cv2.invertAffineTransform(matRotation)
    else:
        reverseMatRotation = None
    resize_ratio = opt.resize_ratio

    # 这些配置把局部参考图像素坐标映射到真实 UTM 坐标，也是 PnP 3D 点生成的基础。
    Ref_type = opt.Ref_type  # 参考图类型，例如 HIGH，用于拼接区域配置键。
    initialX = config[f'{region}_{Ref_type}_REF_initialX']
    initialY = config[f'{region}_{Ref_type}_REF_initialY']
    ref_resolution = config[f'{region}_{Ref_type}_REF_resolution']
    dsm_resolution = config[f'{region}_{Ref_type}_DSM_resolution']

    dsm_coor = config[f'{region}_{Ref_type}_DSM_COORDINATE']
    ref_coor = config[f'{region}_{Ref_type}_REF_COORDINATE']
    # dsm_ratio 表示 DSM 像素相对于参考图像素的尺度关系。
    dsm_ratio = dsm_resolution / ref_resolution
    # dsm_offset 描述同一地理锚点在参考图坐标和 DSM 坐标之间的像素偏移。
    dsm_coor_scaled = [dsm_coor[0] * dsm_ratio, dsm_coor[1] * dsm_ratio]
    dsm_offset = (int(dsm_coor_scaled[0] - ref_coor[0]), int(dsm_coor_scaled[1] - ref_coor[1]))

    if resize_ratio<1:
        # 匹配阶段可以缩小 UAV 图像以节省计算量，后面会用 resize_ratio 把点坐标还原。
        uav_img = cv2.resize(uav_img0, None, fx=resize_ratio, fy=resize_ratio)
    else:
        uav_img = uav_img0

    # 下面这些列表按检索候选顺序一一对应，最终由 select_best_index_fusion 统一选择最佳候选。
    BLH_list = []
    inliers_list = []
    reproj_error_list = []
    angle_list = []
    retrieval_score_subset = []
    time_list = []
    uncertainty_list = []

    if not isinstance(refLocY_list, list):
        # 当只传入一个候选窗口时，也包装成列表，保证后面的循环逻辑统一。
        refLocX_list = [refLocX_list]
        refLocY_list = [refLocY_list]

    # 处理 retrieval_scores，确保长度匹配
    if retrieval_scores is not None:
         # 转换为 list 或 numpy
         if isinstance(retrieval_scores, np.ndarray):
             scores_list = retrieval_scores.flatten().tolist()
         else:
             scores_list = list(retrieval_scores)
    else:
         scores_list = [0] * len(refLocY_list)

    # 只对检索排名前 top_n 的参考窗口做精匹配和 PnP，控制运行时间。
    top_n = min(method_dict['retrieval_topn'], len(refLocY_list))

    for index in range(top_n):
        # 每个候选窗口保存一张 RANSAC 可视化图，文件名包含它的 Top-K 排名。
        ransac_name = '/top{}_ransac.png'.format(index+1)
        refLocY = refLocY_list[index]
        refLocX = refLocX_list[index]
        current_score = scores_list[index] if index < len(scores_list) else 0 # 获取当前分数


        # 检索窗口可能经过 shift/scale 调整，因此每个候选可以有不同的裁剪高宽。
        curr_cut_H = cut_H_list[index] if isinstance(cut_H_list, list) else cut_H_list
        curr_cut_W = cut_W_list[index] if isinstance(cut_W_list, list) else cut_W_list

        # 边界保护 (使用动态尺寸)
        # refLocX/refLocY 在本代码中分别对应 row/col 起点，超出参考图边界的候选直接跳过。
        if refLocX + curr_cut_W > ref_image.shape[0] or refLocY + curr_cut_H > ref_image.shape[1]:
            continue

        # 裁切 (使用动态尺寸)
        # fineRef 是当前 Top-K 候选参考窗口，用于和 UAV 图像做局部特征匹配。
        fineRef = ref_image[refLocX:refLocX+curr_cut_W, refLocY:refLocY+curr_cut_H]
        # finescale 表示 UAV 与参考图分辨率比例，resize_ratio/finescale 用于让两图尺度更接近。
        fineRef = cv2.resize(fineRef, None, fx=resize_ratio/finescale, fy=resize_ratio/finescale)

        match_time_start = time.time()
        # 调用匹配模型
        # 不同匹配器返回的 Sen_pts/Ref_pts 都约定为 UAV 图点、参考窗口图点和匹配置信度。
        if Model_name == 'Roma':
            Sen_pts, Ref_pts, mconf = Roma_match(uav_img, fineRef, matching_model, save_path, ransac_name, need_ransac=True, show_matches=False)
        elif Model_name == 'RoMaV2':  # 在前一个条件不满足时继续判断另一个可选情况。
            Sen_pts, Ref_pts, mconf = RoMaV2_match(uav_img, fineRef, matching_model, save_path, ransac_name, need_ransac=True, show_matches=False)
        elif 'MINIMA' in Model_name:  # 在前一个条件不满足时继续判断另一个可选情况。
            Sen_pts, Ref_pts, mconf = MINIMA_match(uav_img, fineRef, matching_model, save_path, ransac_name, need_ransac=True, show_matches=False)
        else:
            print(f'Method name {Model_name} is wrong!!!')

        match_time_end = time.time()
        # 精匹配耗时单独记录，后面和 PnP 耗时一起返回用于性能统计。
        single_match_time = match_time_end-match_time_start

        # 转成 numpy 数组，方便后续筛选函数用布尔掩码或下标数组同步过滤。
        pts_uav = np.array(Sen_pts)
        pts_ref = np.array(Ref_pts)
        mconf = np.array(mconf)

        """C-SATSF Mechanism"""
        #------------------------------------------------------------#
        # Spatial Equalization
        if len(pts_uav) > 50:
            pts_uav, pts_ref, mconf = filter_matches_spatial_grid(pts_uav, pts_ref, mconf, img_shape=uav_img.shape, grid_size=8) # 10
        # Texture Verification
        if len(pts_uav) > 40:
            pts_uav, pts_ref, mconf = filter_by_joint_saliency(
                uav_img, fineRef, pts_uav, pts_ref, mconf,
                alpha=0.5,       # Texture bonus weight
                min_samples=15   # backup threshold for fallback (if too strict)
            )
        # Structure-Consistent Refinement
        ## Topologic
        if len(pts_uav) > 30:
            pts_uav, pts_ref, mconf = filter_matches_delaunay_topology(
                pts_uav, pts_ref, mconf,
                area_ratio_threshold=0.4 # allow 40% area ratio deviation
            )
        ## Geometric
        if len(pts_uav) > 8:
            pts_uav, pts_ref, mconf = filter_matches_geometric_consistency(
                    pts_uav, pts_ref, mconf,
                    tolerance_scale=0.3,
                    tolerance_angle=20
            )
        #------------------------------------------------------------#

        if len(pts_uav) > 8:
            # 先用单应性 RANSAC 去掉明显不满足平面几何关系的匹配点，再进入 PnP。
            src_pts = np.float32(pts_uav).reshape(-1, 1, 2)
            dst_pts = np.float32(pts_ref).reshape(-1, 1, 2)
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.USAC_MAGSAC, 3.0, maxIters=5000, confidence=0.9999)  # cv2.findHomography 用 RANSAC/MAGSAC 估计两图平面单应矩阵，并通过 mask 标出几何一致的内点。
            if mask is not None:
                # mask=True 的点是单应性内点，UAV 点和参考点必须同步过滤。
                inliers_bool = mask.ravel().astype(bool)
                pts_uav = pts_uav[inliers_bool]
                pts_ref = pts_ref[inliers_bool]
            else:
                # RANSAC 没有得到可用模型时，把该候选视为没有可靠匹配。
                pts_uav, pts_ref = np.empty((0, 2)), np.empty((0, 2))
        else:
            # 点太少无法做稳定几何验证，也不足以支撑后续 PnP，直接置为空。
            pts_uav, pts_ref = np.empty((0, 2)), np.empty((0, 2))


        # 后续可视化函数使用 list，这里把过滤后的 numpy 点集转回普通列表。
        Sen_pts = pts_uav.tolist()
        Ref_pts = pts_ref.tolist()
        # 默认质量指标设为失败值；只有 PnP 成功后才会被真实值覆盖。
        reproj_error = float('inf')
        pose_unc = float('inf')
        cam_angle = None
        inliers_count = 0

        # 匹配点足够时，构造 2D-3D 对应关系并求解 PnP 位姿。
        if len(Ref_pts)>=5:
            # Ref_pts 是候选窗口内部、且经过 fineRef resize 后的坐标；这里还原到局部参考大图坐标。
            refCoordinate = np.array(Ref_pts)/resize_ratio*finescale + np.array([refLocY, refLocX])  # 视场中心齐次像素坐标，用于仿射变换。
            if opt.pose_priori == 'yp':
                # 如果参考图被旋转过，先把匹配点从旋转图坐标系变回原始参考图坐标系。
                refCoordinate1 = np.hstack([refCoordinate, np.ones((refCoordinate.shape[0], 1))])
                refCoordinate = refCoordinate1 @ reverseMatRotation.T  # 视场中心齐次像素坐标，用于仿射变换。
                # 参考图列坐标对应 UTM_X，行坐标对应 UTM_Y 的反方向。
                UTM_X = refCoordinate[:, 0] * ref_resolution + initialX
                UTM_Y = initialY - refCoordinate[:, 1] * ref_resolution
            else:
                UTM_X = refCoordinate[:, 0] * ref_resolution + initialX
                UTM_Y = initialY - refCoordinate[:, 1] * ref_resolution

            # 用参考图坐标和 DSM/REF 锚点偏移找到同一地理位置在 DSM 图上的像素位置。
            dsm_x = refCoordinate[:, 1] + dsm_offset[1]
            dsm_y = refCoordinate[:, 0] + dsm_offset[0]
            # 再根据两图分辨率差，把参考图尺度下的 DSM 坐标换成 DSM 原始像素坐标。
            dsm_x, dsm_y = (dsm_x + 1) / dsm_ratio - 1, (dsm_y + 1) / dsm_ratio - 1
            # DSM 采样坐标必须裁剪到图像范围内，避免边缘匹配点越界。
            dsm_x1 = np.clip(dsm_x.astype(int), 0, dsm_image.shape[0] - 1)
            dsm_y1 = np.clip(dsm_y.astype(int), 0, dsm_image.shape[1] - 1)
            # DSM 提供每个参考图匹配点的高度，和 UTM_X/UTM_Y 一起组成 PnP 的 3D 世界点。
            DSM = dsm_image[dsm_x1, dsm_y1]

            # UAV 图像点也要还原到原始 UAV 图尺寸坐标，才能和原始相机内参 K 对齐。
            match_points = np.array(Sen_pts)/resize_ratio

            BLH, cam_angle, inliers_count, inliers_indices, reproj_error, pose_unc = estimate_drone_pose(
                region, config, match_points, K, UTM_X, UTM_Y, DSM,
                prior_pitch= prior_pitch
            )
            if config['SHOW_RETRIEVAL_RESULT']:
                # 保存当前候选中最终 PnP 内点的连线图，便于人工检查匹配质量。
                process_and_save_matches(Sen_pts, Ref_pts, inliers_indices, uav_img, fineRef, save_path+f'/{index+1}-{inliers_count}.png')
        else:
            # 匹配点不足时无法 PnP，写入 None 坐标和 0 内点，后续候选融合会自动降权。
            BLH = {'B': None, 'L': None, 'H': None}
            inliers_count = 0

        PnP_time_end = time.time()
        single_PnP_time = PnP_time_end - match_time_end
        time_list.append([single_match_time, single_PnP_time])


        # 所有候选的定位结果和质量指标按同一 index 保存，后续融合选择时依赖这种一一对应关系。
        BLH_list.append(BLH)
        inliers_list.append(inliers_count)
        reproj_error_list.append(reproj_error)
        angle_list.append(cam_angle)
        retrieval_score_subset.append(current_score)
        uncertainty_list.append(pose_unc)

    match_time = [t[0] for t in time_list]
    pnp_time = [t[1] for t in time_list]

    return BLH_list, inliers_list, match_time, pnp_time, reproj_error_list, retrieval_score_subset, angle_list, uncertainty_list  # 返回所有候选的位姿、质量指标和耗时，供后续融合选择。

def process_and_save_matches(Sen_pts, Ref_pts, inliers, uav_image, ref_image, save_path):  # 把 PnP 内点匹配画成连线图并保存。
    # inliers 可能来自 solvePnP，格式可能是 [[idx], ...]，也可能已经是一维下标；这里先统一取出内点匹配。
    if len(inliers) > 0:
        if isinstance(inliers[0], (list, np.ndarray, tuple)):
            Sen_pts_temp = [Sen_pts[i[0]] for i in inliers]
            Ref_pts_temp = [Ref_pts[i[0]] for i in inliers]
        else:
            Sen_pts_temp = [Sen_pts[i] for i in inliers]
            Ref_pts_temp = [Ref_pts[i] for i in inliers]
    else:
        Sen_pts_temp = []
        Ref_pts_temp = []

    # 两张图高度可能不同，可视化画布高度取较大值，宽度为左右拼接后的总宽度。
    h1, w1 = uav_image.shape[:2]
    h2, w2 = ref_image.shape[:2]

    height = max(h1, h2)
    width = w1 + w2
    # 新建黑色画布，左侧放 UAV 图，右侧放参考窗口图。
    vis_img = np.zeros((height, width, 3), dtype=np.uint8)

    vis_img[:h1, :w1, :] = uav_image
    vis_img[:h2, w1:w1+w2, :] = ref_image

    for pt1, pt2 in zip(Sen_pts_temp, Ref_pts_temp):
        # UAV 点在左图坐标系中直接绘制，参考点需要加上左图宽度，平移到右侧画布。
        pt1 = (int(pt1[0]), int(pt1[1]))
        pt2 = (int(pt2[0] + w1), int(pt2[1]))

        # 绿色连线表示一个最终保留下来的内点匹配。
        cv2.line(vis_img, pt1, pt2, (0, 255, 0), thickness=1, lineType=cv2.LINE_AA)

        # 红点标记匹配点端点，方便观察内点是否集中在合理区域。
        cv2.circle(vis_img, pt1, 2, (0, 0, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(vis_img, pt2, 2, (0, 0, 255), -1, lineType=cv2.LINE_AA)

    # 保存拼接后的内点连线图，用于调试单个候选窗口的匹配质量。
    cv2.imwrite(save_path, vis_img)

def pos2error(truePos, BLH_list, inliers_list, reproj_error_list, retrieval_score_subset, angle_list, uncertainty_list):  # 选择最佳候选并计算它相对真值的定位误差。
    """
    从多个候选位姿中选出最佳结果，并计算它相对真值的定位和姿态误差。
    """
    if len(inliers_list) == 0:
        # 没有任何候选时返回约定的大误差，保证外层统计不会因为 None 崩掉。
        return None, 10000, None  # 返回 None 表示当前样本没有可评估的有效结果。

    # 先融合几何质量、检索分数和空间一致性，得到最终候选下标。
    max_index = select_best_index_fusion(inliers_list, reproj_error_list, retrieval_score_subset, uncertainty_list, BLH_list)

    # 根据最佳下标取出对应的经纬高和姿态角；这些列表在 Match2Pos_all 中按候选顺序同步写入。
    best_BLH = BLH_list[max_index]
    best_angle = angle_list[max_index]

    # 使用选中的候选位姿计算水平、垂直和姿态误差。
    detailed_error = calculate_6dof_errors(truePos, best_BLH, best_angle)


    if detailed_error is None:
        return None, 10000, None  # 返回 None 表示当前样本没有可评估的有效结果。

    return detailed_error, detailed_error['err_horz'], detailed_error['pred_lon']  # 返回详细误差字典、水平误差和预测经度。


def computeCameraMatrix(truePos):  # 根据相机元数据构造内参矩阵 K。
    """根据图像尺寸、传感器尺寸和焦距估算相机内参矩阵 K。"""
    # imW0/imH0 是原始 UAV 图像像素尺寸，决定主点位置和像素焦距换算。
    imW0 = truePos['width']
    imH0 = truePos['height']
    # cameraSize 是传感器对角线物理尺寸，focal 是物理焦距。
    cameraSize = truePos['cam_size']
    focal = truePos['focal_len']
    # 用传感器对角线除以图像对角线像素数，估计单个像素的物理尺寸。
    pixelSize_x = cameraSize / np.sqrt(imW0**2 + imH0**2)
    pixelSize_y = cameraSize / np.sqrt(imW0**2 + imH0**2)
    # 物理焦距除以像素尺寸，得到以像素为单位的焦距。
    focalx = focal / pixelSize_x
    focaly = focal / pixelSize_y
    # 默认主点在图像中心。
    centerX = imW0 / 2
    centerY = imH0 / 2
    # OpenCV PnP 使用的标准 3x3 相机内参矩阵。
    K = np.array([
        [focalx, 0, centerX],
        [0, focaly, centerY],
        [0, 0, 1]
    ])
    return K  # 返回 OpenCV PnP 所需的 3x3 相机内参矩阵。

def estimate_drone_pose(region, config, match_points, K, UTM_X, UTM_Y, DSM, dist_coeffs=None, prior_pitch=None):  # 用 2D 图像点、3D 地图点和相机内参估计无人机位姿。
    """利用 UAV 图像 2D 点和参考图/DSM 生成的 3D 点，通过 PnP 估计无人机位姿。"""
    # 每个参考匹配点提供 UTM_X、UTM_Y 和 DSM 高程，组成 PnP 的世界坐标点。
    pose_3d = np.column_stack((UTM_X, UTM_Y, DSM))
    # 如果没有给畸变参数，就假设图像已经近似无畸变。
    if dist_coeffs is None: dist_coeffs = np.zeros((5, 1))

    # 先设置失败默认值；如果 RANSAC 或优化失败，函数会返回这些保守指标。
    reproj_error = float('inf')
    pose_uncertainty = float('inf')
    if len(pose_3d) < 4:
        # PnP 至少需要 4 组 2D-3D 对应点，点太少直接判定失败。
        return {'B': None, 'L': None, 'H': None}, None, 0, [], reproj_error, float('inf')  # 返回失败位姿占位值，后续候选融合会将其视为低质量候选。

    try:  # 尝试执行可能因为几何退化或依赖版本差异而失败的步骤。
        # 优先使用 USAC_MAGSAC 做鲁棒 PnP，减少误匹配点对初始位姿的影响。
        retval, rvec, tvec, inliers = cv2.solvePnPRansac(pose_3d, match_points, K, dist_coeffs, flags=cv2.USAC_MAGSAC, reprojectionError=8.0, iterationsCount=1000, confidence=0.999)  # cv2.solvePnPRansac 用 3D-2D 对应点和相机内参估计外参 rvec/tvec，并用 RANSAC 抑制外点。
    except AttributeError:  # 出现异常时走保守回退，避免单个失败样本中断整个定位流程。
        # 旧版 OpenCV 可能没有 USAC_MAGSAC，退化为 EPNP 保持兼容。
        retval, rvec, tvec, inliers = cv2.solvePnPRansac(pose_3d, match_points, K, dist_coeffs, flags=cv2.SOLVEPNP_EPNP, reprojectionError=8.0, iterationsCount=1000, confidence=0.999)

    if inliers is None or len(inliers) < 5:
        # 内点太少说明当前候选窗口无法提供稳定位姿，返回失败结果。
        return {'B': None, 'L': None, 'H': None}, None, 0, [], reproj_error, float('inf')  # 返回失败位姿占位值，后续候选融合会将其视为低质量候选。

    # solvePnPRansac 返回的内点下标通常是二维数组，flatten 后方便索引点集。
    inliers = inliers.flatten()
    # 只用 RANSAC 内点进行后续非线性优化，避免外点影响精修结果。
    obj_pts_in = pose_3d[inliers]
    img_pts_in = match_points[inliers]

    # GA-PnP pose optimization
    def cost_function(params, obj_points, img_points, K, dist, target_pitch):  # 最小二乘优化的残差函数，同时约束重投影误差、roll 和 pitch。
        # params 前 3 维是旋转向量，后 3 维是平移向量。
        r_vec = params[:3]
        t_vec = params[3:]

        # reprojection error
        # 把 3D 点投影回图像，投影点和观测匹配点的差就是优化的主要残差。
        proj_points, _ = cv2.projectPoints(obj_points, r_vec, t_vec, K, dist)  # cv2.projectPoints 根据当前外参和内参把 3D 世界点投影回 2D 图像平面。
        residuals = (img_points - proj_points.squeeze()).ravel()

        # roll and pitch constraints
        # 旋转矩阵转到 Camera -> World 后，可以从相机轴在世界系中的方向构造姿态先验残差。
        R_mat, _ = cv2.Rodrigues(r_vec)
        R_wc = R_mat.T  # 相机到世界的旋转矩阵，用于解释相机轴在世界系中的方向。

        ## roll constraint
        # 下视无人机通常 roll 较小，用相机右方向的竖直分量约束横滚，降低姿态自由度噪声。
        cam_right_z = R_wc[2, 0]
        roll_residual = np.array([cam_right_z * 1000.0])
        extra_residuals = [roll_residual]

        ## pitch constraint
        if target_pitch is not None:
            # 如果上游提供 pitch 先验，就把当前光轴俯仰角与先验的差加入残差。
            cam_fwd = R_wc[:, 2]
            up = cam_fwd[2]
            horiz = np.sqrt(cam_fwd[0]**2 + cam_fwd[1]**2)
            curr_pitch = np.degrees(np.arctan2(up, horiz))
            pitch_diff = curr_pitch - target_pitch
            pitch_residual = np.array([pitch_diff * 15.0])
            extra_residuals.append(pitch_residual)

        # 返回像素重投影残差和姿态先验残差，least_squares 会同时最小化它们。
        return np.concatenate([residuals] + extra_residuals)  # 返回拼接后的残差向量，least_squares 会最小化这些值。

    # RANSAC 的 rvec/tvec 作为非线性优化初值，通常比从零初始化更稳定。
    x0 = np.hstack((rvec.flatten(), tvec.flatten()))

    try:  # 尝试执行可能因为几何退化或依赖版本差异而失败的步骤。
        # 用最小二乘进一步优化 solvePnPRansac 给出的初始位姿。
        res = least_squares(cost_function, x0, verbose=0, x_scale='jac', ftol=1e-4, method='trf',  # scipy.optimize.least_squares 会最小化 cost_function 返回的残差向量，用于细化 rvec/tvec。
                            args=(obj_pts_in, img_pts_in, K, dist_coeffs, prior_pitch))

        # 根据雅可比矩阵近似估计位姿不确定性。
        try:  # 尝试执行可能因为几何退化或依赖版本差异而失败的步骤。
            J = res.jac
            # H 近似为残差二阶信息，可用于估计参数协方差。
            H = J.T @ J
            n_params = 6
            n_residuals = len(res.fun)
            if n_residuals > n_params:
                # mse 用残差自由度做归一化，避免点数多时不确定性被系统性放大。
                mse = (2.0 * res.cost) / (n_residuals - n_params)
            else:
                mse = 1.0

            H_inv = np.linalg.inv(H)
            cov_matrix = H_inv * mse
            # 协方差矩阵后 3 维对应平移参数，用其迹的平方根作为位置不确定性。
            pos_variance = np.trace(cov_matrix[3:6, 3:6])
            pose_uncertainty = np.sqrt(pos_variance)
        except Exception as e:  # 出现异常时走保守回退，避免单个失败样本中断整个定位流程。
            # 协方差估计可能因 Hessian 奇异失败；此时保留 inf，候选融合会自动降低其可信度。
            pose_uncertainty = float('inf')

        # 使用优化后的参数覆盖初始 RANSAC 位姿。
        x_opt = res.x
        rvec, tvec = x_opt[:3].reshape(3, 1), x_opt[3:].reshape(3, 1)

        # 优化后重新计算平均重投影误差，作为候选质量指标。
        final_residuals = cost_function(x_opt, obj_pts_in, img_pts_in, K, dist_coeffs, prior_pitch)
        num_pixels = len(img_pts_in) * 2
        pixel_residuals = final_residuals[:num_pixels].reshape(-1, 2)
        reproj_error = np.mean(np.linalg.norm(pixel_residuals, axis=1))

    except Exception:  # 出现异常时走保守回退，避免单个失败样本中断整个定位流程。
        # 如果非线性优化失败，仍然保留 RANSAC 初始位姿，保证有机会输出候选结果。
        pass

    # 将 PnP 的旋转和平移转换为相机中心的经纬高和姿态角。
    R1 = rotvector2rot(rvec)
    # OpenCV 外参满足 X_cam = R * X_world + t，因此相机中心为 -R^T t。
    X0 = (-R1.T @ tvec).reshape(-1)
    # PnP 求出的平面位置是 UTM，需要转回经纬度用于评估和结果记录。
    lon, lat = utm2deg(region, config, float(X0[0]), float(X0[1]))
    BLH = {'B': float(lat), 'L': float(lon), 'H': float(X0[2])}

    # 旋转向量转换为项目约定的 [roll, pitch, yaw]。
    cam_angle = angles_from_pnp_rvec_heading_pitch(rvec)

    return BLH, cam_angle, len(inliers), list(inliers), reproj_error, pose_uncertainty  # 返回经纬高、姿态角、内点数、内点下标、重投影误差和位姿不确定性。


def dumpRotateImage(img, degree):  # 按 yaw 先验旋转参考图并返回对应仿射矩阵。
    """旋转图像并返回旋转后的图像以及对应的仿射变换矩阵。"""
    # 原始高宽用于计算旋转后画布尺寸，避免旋转后图像被裁掉。
    height, width = img.shape[:2]
    radians = np.radians(degree)
    # 根据旋转角度估计新画布高宽，包含原图四个角旋转后的完整范围。
    heightNew = int(abs(height * np.cos(radians)) + abs(width * np.sin(radians)))
    widthNew = int(abs(width * np.cos(radians)) + abs(height * np.sin(radians)))

    if img.dtype != np.uint8:
        # PIL 的常规图像旋转更适合 uint8 输入，先做类型转换保证兼容。
        img = img.astype(np.uint8)
    if len(img.shape) == 3:
        # OpenCV 使用 BGR，PIL 使用 RGB，彩色图传给 PIL 前需要转换通道顺序。
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    else:
        img_pil = Image.fromarray(img)

    # expand=True 会自动扩展画布，让旋转后的完整图像都保留下来。
    img_rotated_pil = img_pil.rotate(degree, expand=True, resample=Image.BICUBIC)
    imgRotation = np.asarray(img_rotated_pil)

    if imgRotation.shape[0] != heightNew or imgRotation.shape[1] != widthNew:
       # PIL 的实际输出尺寸可能和手算尺寸有 1 像素差异，后续矩阵平移应以实际尺寸为准。
       heightNew, widthNew = imgRotation.shape[:2]

    if len(imgRotation.shape) == 3:
        # 转回 OpenCV 习惯的 BGR 顺序，保持和项目其他图像处理一致。
        imgRotation = cv2.cvtColor(imgRotation, cv2.COLOR_RGB2BGR)

    # 生成与 PIL 旋转一致的 OpenCV 仿射矩阵，用于同步变换参考图上的点坐标。
    matRotation = cv2.getRotationMatrix2D((width / 2, height / 2), degree, 1.0)
    # 因为旋转后画布变大，矩阵需要额外平移，让原图中心移动到新画布中心。
    matRotation[0, 2] += (widthNew - width) / 2
    matRotation[1, 2] += (heightNew - height) / 2

    return imgRotation, matRotation  # 返回旋转后的图像和对应仿射矩阵，后续可用矩阵反变换匹配点。

def rotvector2rot(rotvector):  # 把 OpenCV 旋转向量转换成旋转矩阵。
    # OpenCV Rodrigues 把 3 维旋转向量转换成 3x3 旋转矩阵。
    Rm = cv2.Rodrigues(rotvector)[0]
    return Rm  # 返回由旋转向量转换得到的 3x3 旋转矩阵。

def utm2deg(region, config, x,y):  # 把 UTM 平面坐标转换成经纬度。
    # config 中保存 UTM 分区编号，这里构造北半球 UTM EPSG:326xx。
    utm_system = config[f'{region}_UTM_SYSTEM']
    # pyproj 会把 UTM 米制坐标转换回 WGS84 经纬度。
    transformer = Transformer.from_crs(f"epsg:326{utm_system[:2]}", "epsg:4326")  # pyproj.Transformer.from_crs 创建从 UTM 坐标系到 WGS84 经纬度坐标系的转换器。
    # transformer.transform 对该 CRS 顺序返回 lat, lon，因此后面按项目约定返回 lon, lat。
    lat, lon = transformer.transform(x, y)
    return lon, lat  # 返回 WGS84 经度和纬度。

def deg2utm(region, config, lon,lat):  # 把经纬度转换成 UTM 平面坐标。
    # 经纬度转 UTM 时使用与当前区域一致的 UTM 分区，保证和参考图坐标系对齐。
    utm_system = config[f'{region}_UTM_SYSTEM']
    transformer = Transformer.from_crs("epsg:4326", f"epsg:326{utm_system[:2]}")  # pyproj.Transformer.from_crs 创建从 WGS84 经纬度到 UTM 坐标系的转换器。
    # 这里按 pyproj 当前调用约定传入 lat, lon，返回米制 x/y。
    x, y = transformer.transform(lat, lon)
    return x, y  # 返回 UTM 平面坐标 X/Y，单位是米。

def rot_to_euler(dcm, lim=None):  # 把方向余弦矩阵转换成欧拉角。
    # 该函数按项目旧版坐标约定把方向余弦矩阵拆成欧拉角，主要用于兼容旧流程。
    r11 = -dcm[1][0]
    r12 = dcm[1][1]
    r21 = dcm[1][2]
    r31 = -dcm[0][2]
    r32 = dcm[2][2]
    r11a = dcm[0][1]
    r12a =  dcm[0][0]
    r1 = np.arctan2(r11, r12)
    # arcsin 输入必须落在 [-1, 1]，clip 用于消除数值误差导致的越界。
    r21 = np.clip(r21, -1, 1)
    r2 = np.arcsin(r21)
    r3 = np.arctan2(r31, r32)
    if lim == 'zeror3':
        # 万向节锁附近第三个角不稳定，zeror3 模式把 r3 固定为 0，并用备用项重算 r1。
        for i in np.where(np.abs(r21) == 1.0)[0]:
            r1[i] = np.arctan2(r11a[i], r12a[i])
            r3[i] = 0
    # 输出转换为角度，并按项目定义调整符号和 180 度偏移。
    camAngle = np.array([-r1 - np.pi, -r2, r3 + np.pi]) * 180 / np.pi;
    return camAngle  # 返回由方向余弦矩阵转换得到的欧拉角数组。

def resolution_size(data, opt):  # 估计 UAV 图像的地面分辨率和方形裁剪尺寸。
    """根据飞行高度、姿态和相机参数估计 UAV 图像的地面分辨率 GSD。"""
    # 图像尺寸用于把地面覆盖的物理尺度换算到每个像素。
    img_width = data['width']
    img_height = data['height']
    # cam_size 和 focal_len 决定视场角大小，进而影响地面覆盖范围。
    cam_size = data['cam_size']
    focal_len = data['focal_len']

    if opt.pose_priori == 'unknown':
        # 没有姿态先验时按正射下视处理，避免 pitch 缺失导致 GSD 无法估计。
        pitch = -90  # pitch 角转成弧度后的值，用于视场中心投影计算。
    else:
        pitch = data['pitch']  # pitch 角转成弧度后的值，用于视场中心投影计算。
    resolution = (  # 根据飞行高度、俯仰角、传感器尺寸和焦距估算地面分辨率 GSD
        2 * data['rel_height'] / np.sin(-np.pi * pitch / 180) * cam_size / 2 / focal_len  # 估算图像覆盖范围对应的物理尺度
        / sqrt(img_width ** 2 + img_height ** 2)  # 除以图像对角线像素数，得到每像素对应的地面距离
    )

    # 后续检索默认使用 UAV 图像的中心正方形区域，边长取图像短边。
    min_size = min(img_width, img_height)
    size = np.array([min_size, min_size])
    return resolution, size  # 返回估计的 UAV 地面分辨率和方形裁剪尺寸。


def crop_center(image_path, width, height):  # 从图像中心裁剪指定宽高区域。
    # 读取 UAV 图像后裁剪中心区域，作为检索模型的 query 输入。
    img = cv2.imread(image_path)
    original_height, original_width = img.shape[:2]
    # 中心点按原始图像宽高取整。
    center_x, center_y = original_width // 2, original_height // 2
    # 以中心点为基准计算裁剪框四条边。
    left = int(center_x - width // 2)
    top = int(center_y - height // 2)
    right = int(center_x + width // 2)
    bottom = int(center_y + height // 2)

    # 裁剪框靠近边界时做截断，保证切片范围合法。
    left = max(0, left)
    top = max(0, top)
    right = min(original_width, right)
    bottom = min(original_height, bottom)

    # 返回 PIL Image，方便直接接入检索模型的 torchvision transform。
    cropped_img = img[top:bottom, left:right]
    return Image.fromarray(cropped_img)  # 返回 PIL 图像对象，便于后续 resize 和特征变换。

def find_values(config, search_string):  # 在配置字典中查找包含指定字符串的键值。
    # 在配置字典中查找包含指定字符串的键，用于模糊获取某类区域配置。
    results = 'None'
    for key, value in config.items():
        if search_string in key:
            # 如果多个键都匹配，后出现的值会覆盖前面的值。
            results = value
    return results  # 返回查询到的结果集合或指定字段元组，具体含义取决于调用函数。


def load_config_parameters_new(config, opt, region):  # 读取参考图、DSM 和区域分辨率等运行参数。
    # Ref_type 区分不同参考源类型，例如 RGB/thermal 等。
    Ref_type = opt.Ref_type  # 参考图类型，例如 HIGH，用于拼接区域配置键。
    t0 = time.time()
    # ref_image = cv2.imread(config[f'{region}_{Ref_type}_REF_PATH'])
    # tifffile 更适合读取大幅遥感 tiff；读入后转成 OpenCV 使用的 BGR 顺序。
    ref_image = cv2.cvtColor(tifffile.imread(config[f'{region}_{Ref_type}_REF_PATH']), cv2.COLOR_RGB2BGR)  # tifffile.imread 读取大幅 TIFF 参考图，cv2.cvtColor 将 RGB 顺序转为 OpenCV 常用的 BGR 顺序。
    t1 = time.time()
    print(f'[timing] cv2.imread REF  : {(t1-t0)//60:.0f}分{(t1-t0)%60:.1f}秒')
    t0 = time.time()
    # dsm_image = cv2.imread(config[f'{region}_{Ref_type}_DSM_PATH'], cv2.IMREAD_UNCHANGED).astype(np.float32)
    # DSM 是高程数据，保留原始数值并转成 float32，后续作为 PnP 世界点 Z 坐标。
    dsm_image = tifffile.imread(config[f'{region}_{Ref_type}_DSM_PATH']).astype(np.float32)  # tifffile.imread 读取 DSM 高程图，并转成 float32 便于后续作为 PnP 的高度坐标。
    t1 = time.time()
    print(f'[timing] tifffile DSM    : {(t1-t0)//60:.0f}分{(t1-t0)%60:.1f}秒')
    # ref_resolution 是参考图米/像素分辨率，检索窗口和 UTM 转换都依赖它。
    ref_resolution = config[f'{region}_{Ref_type}_REF_resolution']
    save_path = opt.save_dir
    print('Result saved in : {}'.format(save_path))
    return ref_image, dsm_image, save_path, ref_resolution  # 返回参考图、DSM、高层保存路径和参考图分辨率。

def query_data_from_file(file_name, **query):  # 从 JSON 数据列表中查询匹配指定字段的记录。
    # 从 json 文件读取数据后，按多个字段的精确值筛选记录。
    data = read_data_from_file(file_name)
    results = []
    for entry in data:
        # 所有 query 条件都满足时才保留该条记录。
        if all(entry.get(key) == value for key, value in query.items()):
            results.append(entry)
    return results  # 返回查询到的结果集合或指定字段元组，具体含义取决于调用函数。

def read_data_from_file(file_name):  # 从 JSON 文件读取元数据列表。
    # 缺少文件时返回空列表，让上层可以自然处理“没有记录”的情况。
    if not os.path.exists(file_name):
        print("File does not exist!")
        return []  # 返回空列表表示没有可用数据或文件。
    # 数据文件使用 json 存储，通常是 UAV 样本元数据或实验配置记录。
    with open(file_name, 'r') as f:
        data = json.load(f)
    return data  # 返回从 JSON 文件解析出的 Python 数据结构。

def matching_init(method_dict):  # 按匹配方法名称初始化对应匹配模型。
    # matching_method 是字符串配置，下面根据它初始化对应的局部匹配模型。
    method_name = method_dict['matching_method']

    if method_name == 'Roma':
        # RoMa 原版匹配器初始化。
        method_dict['matching_model'] = Roma_Init()  # 把模型或配置参数写入 method_dict，供检索/匹配流程统一读取。

    elif method_name == 'RoMaV2':  # 在前一个条件不满足时继续判断另一个可选情况。
        # RoMaV2 匹配器初始化。
        method_dict['matching_model'] = RoMaV2_Init()  # 把模型或配置参数写入 method_dict，供检索/匹配流程统一读取。

    elif 'MINIMA' in method_name:  # 在前一个条件不满足时继续判断另一个可选情况。
        # 例如: method_name 是 'MINIMA_Roma'
        # 传入 method_name 让 MINIMA_Init 内部去解析是哪种变体
        method_dict['matching_model'] = MINIMA_Init(method_name)  # 把模型或配置参数写入 method_dict，供检索/匹配流程统一读取。
    else:
        print(f'Method name {method_name} is wrong or not supported!!!')

    return method_dict  # 返回写入模型对象和方法参数后的 method_dict。

def retrieval_init(method_dict, config, DINOv2_shared = None):  # 按检索方法名称初始化检索模型和相关配置。
    # 只允许使用配置文件声明过的检索模型，避免拼错模型名后静默运行错误模型。
    if method_dict['retrieval_method'] not in config['RETRIEVAL_METHODS']:
        print('** The input model name is invalid. Please ensure you enter the correct model name. **')
        exit(1)
    else:
        # get_Model 返回检索模型和对应的图像预处理 transform。
        method_dict['retrieval_model'], method_dict['img_transform'] = get_Model(method_dict['retrieval_method'], DINOv2_shared)
        # 检索模型移动到配置指定设备，例如 cuda 或 cpu。
        method_dict['retrieval_model'].to(config['DEVICE'])
        # 将检索相关超参数写回 method_dict，后续 retrieval_all 只依赖 method_dict 即可。
        method_dict['retrieval_cover'] = config['RETRIEVAL_COVER']  # 把模型或配置参数写入 method_dict，供检索/匹配流程统一读取。
        method_dict['retrieval_topn'] = config['RETRIEVAL_TOPN']  # 把模型或配置参数写入 method_dict，供检索/匹配流程统一读取。
        method_dict['retrieval_img_name'] = config['RETRIEVAL_IMG']  # 把模型或配置参数写入 method_dict，供检索/匹配流程统一读取。
        method_dict['retrieval_feat_norm'] = config['RETRIEVAL_FEATURE_NORM']  # 把模型或配置参数写入 method_dict，供检索/匹配流程统一读取。
    return method_dict  # 返回写入模型对象和方法参数后的 method_dict。

def retrieval_all(ref_image, UAV_path, uav_data, ref_resolution, matRotation, save_path, opt, region, config, method_dict):  # 在局部参考图上生成候选窗口、提取特征并按相似度排序。
    '''
    ref_image: 当前裁剪出来的卫星参考图，numpy.ndarray类型
    UAV_path: 无人机热红外图像路径，str类型
    uav_data: 无人机图像的相关数据，字典类型
    ref_resolution: 卫星图像的分辨率，float类型
    matRotation: 之前计算的旋转矩阵，numpy.ndarray类型
    save_path: 结果保存路径，str类型
    opt: 包含各种选项的对象，通常是命令行参数，包含Ref_type等信息
    region: 当前区域的标识，str类型
    config: 包含各种配置参数的字典，包含REF_initialX, REF_initialY等信息
    method_dict: 包含检索方法相关信息的字典，包含retrieval_method, retrieval_model, img_transform等信息

    output: 返回一个包含检索结果的列表，每个元素包含以下信息：
    - order: 检索候选区域的排序索引，numpy.ndarray类型
    - sorted_score: 对应排序索引的检索分数，numpy.ndarray类型
    - retrieval_time_cost: 平均每个候选区域的检索时间，float类型
    - best_start_x: 最佳匹配区域的起始x坐标列表，list类型
    - best_start_y: 最佳匹配区域的起始y坐标列表，list类型
    - best_H_list: 最佳匹配区域的高度列表，list类型
    - best_W_list: 最佳匹配区域的宽度列表，list类型
    - PDE_list: 每个候选区域的检索位置误差指标，list类型
    - finescale: UAV图像相对于参考图像的分辨率比例，float类型
    '''
    if 'CAMP' in method_dict['retrieval_method']:
        # CAMP 的输入尺寸固定为 384，不能沿用 DINOv2/RoMa 常用的 336。
        retrieval_size = 384  # CAMP must use the size of 384
    elif 'Roma' in method_dict['retrieval_method']:
        # RoMa/MINIMA_RoMa 共享的 DINOv2 特征默认使用 336 输入。
        retrieval_size = 336  # the DINOv2 from the RoMa and MINIMA_RoMa use the size of 336
    else:
        retrieval_size = 336  # default size for other methods

    # 当前参考图的地理原点来自裁剪后的 config，而不是原始大图 config。
    Ref_type = opt.Ref_type  # 参考图类型，例如 HIGH，用于拼接区域配置键。
    initialX = config[f'{region}_{Ref_type}_REF_initialX']
    initialY = config[f'{region}_{Ref_type}_REF_initialY']

    # the center of the uav query view in the reference image
    # center_x/center_y 是由真值和姿态估计出来的 UAV 视场中心，用于计算检索候选的 PDE 参考误差。
    center_x, center_y = view_center(region, config, uav_data, initialX, initialY, ref_resolution, matRotation)

    # calculate UAV query GSD and relative scale
    cover = method_dict['retrieval_cover']
    # drone_resolution 是 UAV 图像的米/像素，drone_size 是用于检索的中心正方形尺寸。
    drone_resolution, drone_size = resolution_size(uav_data, opt)
    # finescale 表示 UAV 分辨率相对参考图分辨率的比例，后续精匹配窗口缩放和坐标还原都依赖它。
    finescale = drone_resolution / ref_resolution

    # 根据 UAV 图像 GSD 自适应设置参考图检索窗口大小，并用 crop_gain 调整搜索范围。
    view_size = drone_size * drone_resolution * opt.crop_gain
    # block_size 是参考图上候选窗口的像素尺寸；表达式末尾确保尺寸为偶数，便于以中心点对称裁剪。
    block_size = [math.ceil(view_size[0] / ref_resolution) + (math.ceil(view_size[0] / ref_resolution) % 2 != 0),
                  math.ceil(view_size[1] / ref_resolution) + (math.ceil(view_size[1] / ref_resolution) % 2 != 0)]

    h_ref, w_ref = ref_image.shape[:2]
    # 检索窗口不能大于参考图本身，否则后续滑窗裁剪没有合法范围。
    if block_size[0] >= h_ref: block_size[0] = h_ref - 2
    if block_size[1] >= w_ref: block_size[1] = w_ref - 2

    # 设置最小窗口尺寸，避免极端参数下产生过小的检索块。
    block_size[0] = max(10, block_size[0])
    block_size[1] = max(10, block_size[1])

    # cover 是窗口重叠率，重叠越高 step 越小，候选窗口越密。
    step_size = [int(block_size[0] * (100 - cover) / 100), int(block_size[1] * (100 - cover)/100)]
    step_size[0] = max(1, step_size[0])
    step_size[1] = max(1, step_size[1])

    # 在参考图上生成候选检索窗口中心点，同时避开黑边区域。
    MID = compute_block_mid_wo_black(ref_image, block_size, step_size)
    if len(MID) == 0:
        # 如果黑边过滤后没有任何窗口，就退化为参考图中心窗口，保证流程继续。
        MID = np.array([[h_ref // 2, w_ref // 2]])

    # mids 每行是候选窗口中心点，格式为 [row, col]。
    mids = MID.reshape(-1, 2)

    # UAV query 使用中心裁剪，尺寸由相机参数和图像短边决定。
    UAV_image = crop_center(UAV_path, drone_size[0], drone_size[1])

    retrieval_model = method_dict['retrieval_model']
    img_transform = method_dict['img_transform']
    retrieval_t0 = time.time()
    # 检索模型要求固定输入尺寸，因此把 UAV query resize 到 retrieval_size。
    UAV_image = UAV_image.resize((retrieval_size, retrieval_size))
    # img_transform 输出模型可直接输入的 tensor。
    UAV_img = img_transform(UAV_image)

    # gf: Gallery Features, qf: Query Feature, shifts: List of (sx, sy)
    # extract_features 会对所有候选参考窗口提取 gallery 特征，并对 UAV query 提取 query 特征。
    gf, qf, shifts = extract_features(retrieval_size, config, method_dict, MID, block_size, ref_image, UAV_img, img_transform, retrieval_model)

    retrieval_t1 = time.time()

    # 用向量内积计算 query 与每个候选窗口的相似度；特征已归一化时等价于余弦相似度。
    score = gf @ qf.unsqueeze(-1)
    score = score.squeeze().cpu().numpy()

    if score.ndim == 0:
        # 只有一个候选窗口时，score 会退化成标量，需要包装成数组保持后续逻辑一致。
        order = np.array([0])
        sorted_score = np.array([float(score)])
    else:
        order = np.argsort(score)  # 先得到相似度从低到高的候选下标。
        order = order[::-1] # 反转后变成从高到低，Top-1 就是检索最相似的参考窗口。
        sorted_score = score[order]

    # 平均检索耗时按候选窗口数量加 query 计数粗略归一化。
    retrieval_time_cost = (retrieval_t1 - retrieval_t0)/(len(MID)+1)

    # 下面这些列表按检索排序保存每个候选窗口的左上角、尺寸和 PDE。
    best_start_x = []
    best_start_y = []
    best_H_list = []
    best_W_list = []
    PDE_list = []

    for i in range(len(order)):
        idx = order[i]
        # mid_x/mid_y 实际是候选窗口中心的 row/col；变量名沿用旧代码。
        mid_x, mid_y = mids[idx, :]

        # 默认候选窗口尺寸等于滑窗 block_size，后面可能被模型输出的 scale 修正。
        current_H = block_size[0]
        current_W = block_size[1]

        if shifts is not None and idx < len(shifts):
            # shifts 是检索模型额外预测的窗口中心偏移和尺度，格式可能是 2 元或 3 元。
            shift_data = shifts[idx]

            if len(shift_data) == 3:
                s_col, s_row, s_scale = shift_data
            elif len(shift_data) == 2:
                s_col, s_row = shift_data
                s_scale = 1.0
            else:
                s_col, s_row, s_scale = 0.0, 0.0, 1.0

            # s_scale 修正候选窗口大小，用来适配 UAV 和参考图局部尺度不一致的情况。
            current_H = int(block_size[0] * s_scale)
            current_W = int(block_size[1] * s_scale)

            # s_row/s_col 是相对 block_size 的归一化偏移，换算成像素后移动窗口中心。
            offset_row = s_row * block_size[0]
            offset_col = s_col * block_size[1]

            mid_x += offset_row
            mid_y += offset_col

            # 修正后的窗口中心必须保证整个窗口仍在参考图范围内。
            mid_x = np.clip(mid_x, current_H/2, h_ref - current_H/2)
            mid_y = np.clip(mid_y, current_W/2, w_ref - current_W/2)

        # 由中心点和窗口尺寸得到左上角 row/col。
        start_x = max(0, int(mid_x - current_H / 2))
        start_y = max(0, int(mid_y - current_W / 2))

        best_start_x.append(start_x)
        best_start_y.append(start_y)
        best_H_list.append(current_H)
        best_W_list.append(current_W)

        # PDE 用候选中心到真值视场中心的距离除以窗口尺寸，数值越小代表检索位置越接近真值。
        d_i = ((center_x - mid_y) ** 2 + (center_y - mid_x) ** 2) ** 0.5
        p_i = d_i / block_size[0]
        PDE_list.append(p_i)

    show_n = config['SHOW_RETRIEVAL_IMG_NUM']

    # 可选：保存 UAV 查询图和 Top-N 参考候选窗口的可视化结果。
    if config['SHOW_RETRIEVAL_RESULT']:
        retrieval_img_name = method_dict['retrieval_img_name']
        # 第一列画 UAV query，后面画 Top-N 参考候选窗口。
        fig = plt.figure(figsize=(16, 4))
        ax0 = plt.subplot(1, show_n + 1, 1)
        ax0.axis('off')
        UAV_image_1 = np.array(UAV_image)
        plt.imshow(UAV_image_1[..., ::-1])
        plt.title('UAV')
        for i in range(min(len(mids), show_n)):
            ax = plt.subplot(1, show_n + 1, i + 2)
            ax.axis('off')

            # 取第 i 个排序候选对应的窗口左上角。
            x_s = best_start_x[i]
            y_s = best_start_y[i]
            # 可视化这里仍按原 block_size 截图，主要用于观察 Top-N 检索区域。
            x_e = int(x_s + block_size[0])
            y_e = int(y_s + block_size[1])

            x_e = min(h_ref, x_e)
            y_e = min(w_ref, y_e)

            img = ref_image[x_s:x_e, y_s:y_e]
            if img.size == 0: continue

            if i == 0:
                # 在 UAV query 和 Top-1 参考窗口之间画分隔虚线，突出两侧图像来源不同。
                middle_position = (ax0.get_position().xmax + ax.get_position().xmin) / 2
                fig.add_artist(
                    plt.Line2D([middle_position, middle_position], [0.25, 0.75], color='#CD2626',
                               linestyle='dashed'))
            plt.imshow(img[..., ::-1])
            ax.set_title(f'{i + 1} PDE:{PDE_list[i]:.3f}', color='#1C86EE', fontsize=20)

        plt.ioff()
        save_dir = os.path.dirname(save_path + retrieval_img_name)
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path + retrieval_img_name)
        plt.close(fig)

    # 可选：保存检索窗口经过 shift/scale 修正前后的轨迹图。
    if config['SHOW_RETRIEVAL_RESULT']:
        vis_count = config['SHOW_RETRIEVAL_IMG_NUM']

        gt_rc = (center_y, center_x)

        for rank in range(min(len(order), vis_count)):
            idx = order[rank]

            # 原始中心点来自滑窗 MID，未应用 shift/scale。
            orig_r, orig_c = mids[idx, :]

            # 当前 rank 对应应用 shift/scale 后的窗口尺寸和中心。
            curr_h = best_H_list[rank]
            curr_w = best_W_list[rank]

            new_r = best_start_x[rank] + curr_h / 2.0
            new_c = best_start_y[rank] + curr_w / 2.0

            retrieval_img_name = method_dict['retrieval_img_name']
            base_dir = os.path.dirname(save_path + retrieval_img_name)
            uav_name = os.path.basename(UAV_path).split('.')[0]

            # 每个 Top-K 候选保存一张轨迹图，显示修正前后窗口位置。
            viz_name = f"Traj_Rank{rank+1}_{uav_name}.png"
            traj_save_path = os.path.join(base_dir, viz_name)

            draw_shift_trajectory(
                ref_image=ref_image,
                gt_rc=gt_rc,
                old_center_rc=(orig_r, orig_c),
                new_center_rc=(new_r, new_c),
                old_size=block_size,
                new_size=(curr_h, curr_w),
                save_path=traj_save_path
            )


        print(f"Top-{vis_count} Trajectory visualizations saved to {base_dir}")
    return order, best_start_x, best_start_y, PDE_list, best_W_list, best_H_list, finescale, retrieval_time_cost, sorted_score  # 返回检索排序、候选窗口位置尺寸、尺度、耗时和检索分数。

def compute_block_mid_wo_black(image, block_size, step_size):  # 生成避开黑边区域的检索窗口中心点。
    """生成参考图滑窗中心点，并过滤掉黑边占比过高的候选窗口。"""
    # 用缩略图判断黑边比例，减少遍历候选窗口时的计算量。
    scale = 5
    thresold = 0.9 # valid pixel threshold to filter out black borders
    h, w = image.shape[:2]

    # 缩略图尺寸至少为 1，避免极小图像除以 scale 后得到 0。
    target_h = max(1, int(h / scale))
    target_w = max(1, int(w / scale))
    # 最近邻缩放保留黑边像素的 0 值特征，适合做快速有效区域判断。
    small_img = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_NEAREST)  # cv2.resize 生成缩略图，INTER_NEAREST 保留黑边/非黑边判断所需的像素类别。

    def get_clean_starts(length, blk_len, step):  # 生成覆盖整张图的候选窗口起点，并确保最后一个窗口贴住边界。
        # 先按固定步长生成起点。
        starts = list(range(0, length - blk_len + 1, step))
        # 如果最后一个窗口没有覆盖到图像末尾，就额外补一个贴边窗口。
        if len(starts) == 0 or starts[-1] < length - blk_len:
            starts.append(length - blk_len)
        # 去重并排序，避免图像长度刚好整除时出现重复起点。
        return sorted(list(set(starts)))  # 返回去重并排序后的窗口起点，保证候选窗口覆盖图像边界。

    # x_starts 对应 row 起点，y_starts 对应 col 起点。
    x_starts = get_clean_starts(h, block_size[0], step_size[0])
    y_starts = get_clean_starts(w, block_size[1], step_size[1])

    mids = []

    for start_x in x_starts:
        for start_y in y_starts:
            end_x = start_x + block_size[0]
            end_y = start_y + block_size[1]

            # 把原图窗口坐标映射到缩略图坐标，用小图估计该窗口的非黑区域比例。
            s_sx, s_ex = int(start_x / scale), int(end_x / scale)
            s_sy, s_ey = int(start_y / scale), int(end_y / scale)

            # 缩略图切片至少要有 1 个像素，否则后面 valid_ratio 没有意义。
            if s_ex <= s_sx: s_ex = s_sx + 1
            if s_ey <= s_sy: s_ey = s_sy + 1

            block_small = small_img[s_sx:s_ex, s_sy:s_ey]
            if block_small.size == 0: continue

            if len(block_small.shape) == 3:
                # 彩色图只要任一通道非零，就认为该像素是有效参考图内容。
                valid_mask = np.any(block_small > 0, axis=-1)
            else:
                valid_mask = block_small > 0

            # valid_ratio 是该候选窗口内非黑像素占比，用于过滤遥感图边缘无效区域。
            valid_ratio = np.sum(valid_mask) / valid_mask.size

            if valid_ratio >= thresold:
                # 保存窗口中心点而不是左上角，方便后面应用 shift/scale 修正。
                mid_x = (start_x + end_x) / 2.0
                mid_y = (start_y + end_y) / 2.0
                mids.append([mid_x, mid_y])

    if len(mids) == 0:
        # 极端情况下所有窗口都被判定为黑边，退化返回图像中心，避免检索候选为空。
        return np.array([[h/2.0, w/2.0]])  # 没有可用候选时，退化为只返回图像中心点。

    return np.array(mids)  # 返回所有有效检索窗口中心点，形状为 [N, 2]。

def visualize_final_localization(ref_img, uav_img, true_pos, pred_pos, config, region, save_path, opt):  # 绘制最终定位结果、真值、预测点、FOV 和误差连线。
    """
        将最终定位结果画到参考图上，包括真值、预测位置、视场范围、方向箭头和误差连线。
    """

    try:
        # 在参考图副本上绘制，避免修改调用者传入的原始图像。
        vis_img = ref_img.copy()
        h, w = vis_img.shape[:2]

        # 可视化相关的辅助图像保存到最终结果图相同目录。
        base_dir = os.path.dirname(save_path)

        # 保存原始 UAV 查询图，便于和最终定位图一起检查。
        if uav_img is not None:
            cv2.imwrite(os.path.join(base_dir, 'final_uav_raw.jpg'), uav_img)

        # 保存当前裁剪后的卫星参考图。
        cv2.imwrite(os.path.join(base_dir, 'final_sat_raw.jpg'), ref_img)

        Ref_type = opt.Ref_type  # 参考图类型，例如 HIGH，用于拼接区域配置键。
        # 当前参考图左上角的 UTM 坐标和分辨率，用于把经纬度投影到像素坐标。
        initialX = config[f'{region}_{Ref_type}_REF_initialX']
        initialY = config[f'{region}_{Ref_type}_REF_initialY']
        ref_res = config[f'{region}_{Ref_type}_REF_resolution']  # 参考图分辨率，单位是米/像素。

        # [SCI Colors]
        # OpenCV 使用 BGR 颜色顺序。
        COLOR_GT = (0, 255, 127)
        COLOR_PRED = (60, 20, 220)
        COLOR_LINE = (255, 255, 0)
        COLOR_FOV = (0, 255, 255)

        MARKER_SIZE = 12
        ARROW_LEN = 45

        # 将真实经纬度转换为参考图像素坐标。
        t_utm_x, t_utm_y = deg2utm(region, config, true_pos['lon'], true_pos['lat'])
        # UTM_X 对应图像列，UTM_Y 因为图像行向下增长，所以用 initialY 减去当前 Y。
        t_col = int((t_utm_x - initialX) / ref_res)
        t_row = int((initialY - t_utm_y) / ref_res)

        # 将预测经纬度转换为参考图像素坐标；预测失败时使用无效坐标占位。
        has_pred = (pred_pos.get('lon') is not None)
        if has_pred:
            p_utm_x, p_utm_y = deg2utm(region, config, pred_pos['lon'], pred_pos['lat'])
            p_col = int((p_utm_x - initialX) / ref_res)
            p_row = int((initialY - p_utm_y) / ref_res)
        else:
            p_col, p_row = -1, -1

        # 在参考图上画出真实 UAV 视场范围，并额外保存该区域裁剪图。
        if 0 <= t_col < w and 0 <= t_row < h:
            # 根据相机参数估计 UAV 图像对应的地面分辨率。
            uav_res, uav_size_px = resolution_size(true_pos, opt)
            uav_size_px = [1280, 1024] # use the original UAV image size
            # UAV 图像像素换算到参考图像素时，需要乘以两者 GSD 的比值。
            scale_factor = uav_res / ref_res  # 参考图像素到 DSM 像素的比例因子。

            # 注意这里宽高对应 UAV 图像的列/行尺寸，最终转换为参考图上的像素框。
            box_w_sat = int(uav_size_px[1] * scale_factor)
            box_h_sat = int(uav_size_px[0] * scale_factor)

            # 以真实位置为中心构造 UAV 视场在参考图上的近似矩形范围。
            x1 = int(t_col - box_w_sat / 2)
            y1 = int(t_row - box_h_sat / 2)
            x2 = int(t_col + box_w_sat / 2)
            y2 = int(t_row + box_h_sat / 2)

            cv2.rectangle(vis_img, (x1, y1), (x2, y2), COLOR_FOV, 2, cv2.LINE_AA)
            cv2.putText(vis_img, "FOV", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_FOV, 1)

            # 裁剪保存 FOV 区域时要先把范围截断到参考图内部。
            c_x1, c_y1 = max(0, x1), max(0, y1)
            c_x2, c_y2 = min(w, x2), min(h, y2)

            if c_x2 > c_x1 and c_y2 > c_y1:
                # 单独保存真值视场裁剪图，便于和 UAV 原图进行人工对照。
                sat_fov_crop = ref_img[c_y1:c_y2, c_x1:c_x2]
                cv2.imwrite(os.path.join(base_dir, 'final_sat_fov_crop.jpg'), sat_fov_crop)
        # ============================================================

        # 画出真实位置和预测位置之间的误差连线。
        if has_pred and 0 <= t_col < w and 0 <= t_row < h and 0 <= p_col < w and 0 <= p_row < h:
            cv2.line(vis_img, (t_col, t_row), (p_col, p_row), COLOR_LINE, 2, cv2.LINE_AA)

        # 绘制真实位置和真实 yaw 方向。
        if 0 <= t_col < w and 0 <= t_row < h:
            # 真值位置用圆圈和十字同时标记，便于在复杂遥感背景上识别。
            cv2.circle(vis_img, (t_col, t_row), MARKER_SIZE, COLOR_GT, 2, cv2.LINE_AA)
            cv2.drawMarker(vis_img, (t_col, t_row), COLOR_GT, cv2.MARKER_CROSS, 15, 2, cv2.LINE_AA)

            if 'yaw' in true_pos and true_pos['yaw'] is not None:
                # yaw 约定为北偏东为正；图像坐标 y 轴向下，所以 dy 需要取 -cos。
                yaw_rad = np.deg2rad(true_pos['yaw'])
                dx, dy = np.sin(yaw_rad), -np.cos(yaw_rad)
                end_x = int(t_col + ARROW_LEN * dx)
                end_y = int(t_row + ARROW_LEN * dy)
                cv2.arrowedLine(vis_img, (t_col, t_row), (end_x, end_y), COLOR_GT, 2, cv2.LINE_AA, tipLength=0.25)

            cv2.putText(vis_img, "GT", (t_col + 15, t_row - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_GT, 2)

        # 绘制预测位置和预测 yaw 方向。
        if has_pred and 0 <= p_col < w and 0 <= p_row < h:
            # 预测位置用白色外圈和红色内点叠加，避免在深色或浅色背景中丢失。
            cv2.circle(vis_img, (p_col, p_row), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(vis_img, (p_col, p_row), 4, COLOR_PRED, -1, cv2.LINE_AA)

            if 'yaw' in pred_pos and pred_pos['yaw'] is not None:
                # 预测 yaw 使用同一坐标约定绘制箭头，便于和真值方向直接比较。
                yaw_rad = np.deg2rad(pred_pos['yaw'])
                dx, dy = np.sin(yaw_rad), -np.cos(yaw_rad)
                end_x = int(p_col + ARROW_LEN * dx)
                end_y = int(p_row + ARROW_LEN * dy)
                cv2.arrowedLine(vis_img, (p_col, p_row), (end_x, end_y), COLOR_PRED, 2, cv2.LINE_AA, tipLength=0.25)

            cv2.putText(vis_img, "Pred", (p_col + 15, p_row + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_PRED, 2)

        # 保存包含 GT、Pred、FOV 和误差连线的最终可视化图。
        cv2.imwrite(save_path, vis_img)

    except Exception as e:
        # 可视化失败不应该中断主实验流程，因此只打印警告和堆栈。
        print(f"Visualization Warning: {e}")
        import traceback
        traceback.print_exc()


def draw_shift_trajectory(ref_image, gt_rc, old_center_rc, new_center_rc, old_size, new_size, save_path):  # 绘制检索窗口修正前后的移动轨迹。
    """
    绘制检索窗口经过 shift/scale 修正前后的轨迹和尺度变化。
    """
    # 在参考图副本上绘制，保持输入图像不被污染。
    vis_img = ref_image.copy()
    H, W = vis_img.shape[:2]

    def draw_box(img, center_rc, box_size, color, thickness=2, style='solid'):  # 在可视化图上按中心点和尺寸绘制矩形框。
        # center_rc 使用 (row, col)，但 OpenCV 绘图点使用 (col, row)，下面会转换。
        r, c = center_rc
        h_curr, w_curr = box_size

        pt1 = (int(c - w_curr/2), int(r - h_curr/2)) # left up (Col, Row)
        pt2 = (int(c + w_curr/2), int(r + h_curr/2)) # right down (Col, Row)

        # 将窗口角点裁剪到图像内部，避免绘图坐标超出画布。
        pt1 = (max(0, pt1[0]), max(0, pt1[1]))
        pt2 = (min(W, pt2[0]), min(H, pt2[1]))

        # 返回窗口中心的 OpenCV 坐标，供后面画中心移动箭头。
        cv2.rectangle(img, pt1, pt2, color, thickness)
        return (int(c), int(r))  # 返回矩形框中心点的列、行像素坐标，供箭头绘制使用。

    # 绘制检索窗口修正前的位置。
    pt_old = draw_box(vis_img, old_center_rc, old_size, (255, 200, 0), thickness=2)

    # 绘制检索窗口经过 shift/scale 修正后的位置。
    pt_new = draw_box(vis_img, new_center_rc, new_size, (0, 0, 255), thickness=4)

    # 用箭头表示窗口中心从原始位置移动到修正后位置。
    if pt_old != pt_new:
        cv2.arrowedLine(vis_img, pt_old, pt_new, (0, 255, 255), thickness=3, line_type=cv2.LINE_AA, tipLength=0.2)

    # 绘制真实位置作为对照。
    gt_r, gt_c = int(gt_rc[0]), int(gt_rc[1])
    if 0 <= gt_r < H and 0 <= gt_c < W:
        cv2.drawMarker(vis_img, (gt_c, gt_r), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=30, thickness=3)
        cv2.putText(vis_img, "GT", (gt_c + 10, gt_r - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 记录窗口尺度变化信息。
    # scale_ratio 只记录高度比例；当前窗口是等比例缩放时可代表整体尺度变化。
    scale_ratio = new_size[0] / old_size[0]
    info_text = f"Shifted | Scale: {scale_ratio:.2f}x"

    # 在图上标注颜色含义和尺度变化。
    cv2.putText(vis_img, "Blue: Orig / Red: Elastic Shift", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(vis_img, info_text, (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # 保存轨迹可视化图。
    cv2.imwrite(save_path, vis_img)
