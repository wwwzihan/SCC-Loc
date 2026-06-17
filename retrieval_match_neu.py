#!/usr/bin/env python3

"""
NEU 单图检索评估脚本。

整体流程：
1. 读取一个 UAV 查询图像文件夹和一张 NEU 卫星参考大图。
2. 按固定窗口把卫星大图切成候选 patch。
3. 用 DINOv2 或 DINOv3 提取检索特征。
4. 用 UAV 查询图特征和所有卫星 patch 特征做相似度排序。
5. 统计 Top-K 检索窗口是否包含 UAV 文件名中记录的真实 UTM 位置。
6. 保存检索候选、每张 query 和整体指标的 CSV 结果。
"""

from __future__ import annotations  # 允许类型注解延迟求值，避免运行时解析某些前向类型。

import argparse  # 用于定义和解析命令行参数。
import csv  # 用于把逐候选和逐 query 的评估结果保存为 CSV。
import random  # 用于按 seed 可复现地抽样 query 图像。
from pathlib import Path  # 用 Path 管理文件和目录路径，比字符串拼接更稳定。

import cv2  # 用 OpenCV 读取、缩放、保存图像，并绘制检索框。
import numpy as np  # 用于数组计算、排序、相似度和面积统计。
import torch  # 用于运行 DINO 检索模型。
import torch.nn.functional as F  # 用于对特征做 L2 normalize。
from PIL import Image  # DINO transform 接收 PIL 图像，因此需要从 OpenCV 图像转换。
from tqdm import tqdm  # 用于显示卫星 patch 特征提取和查询循环进度。

from Matching_Models.MINIMA.MINIMA_match1 import MINIMA_Init  # 初始化 MINIMA_Roma，用其中的 DINOv2 backbone 做检索。
from Retrieval_Models.DINOv2_Shared import (  # 复用 MINIMA_Roma 内部 DINOv2 backbone 构造检索模型。
    get_MINIMA_Roma_DINOv2_model,  # 把共享 backbone 包装成输出全局检索特征的模型。
    get_MINIMA_Roma_DINOv2_transform,  # 获取和共享 DINOv2 输入匹配的图像预处理 transform。
)
from Retrieval_Models.DINOv3.get_DINOv3 import get_DINOv3_model, get_DINOv3_transform


def parse_args():
    """定义脚本的命令行参数，并返回解析后的 args。

    返回:
        argparse.Namespace: 命令行参数对象，字段包括字符串路径、整数 Top-K、布尔开关和设备名等。

    常用方式示例：
    python3 retrieval_match_neu.py --num_queries 100 --topk 10
    """
    parser = argparse.ArgumentParser("NEU retrieval only")  # 创建命令行解析器。

    parser.add_argument(  # 查询 UAV 图像所在目录。
        "--uav_dir",  # 参数名，命令行中写作 --uav_dir xxx。
        default="Data/Thermal-UAV/neu_test/neu/city/Optical",  # 默认使用 NEU 测试集 city/Optical 目录。
    )
    parser.add_argument(  # 单张卫星参考大图路径。
        "--ref",  # 参数名，命令行中写作 --ref xxx。
        default="Data/Reference_map/neu/@533173@4624292@534836@4622650@.jpg",  # 默认参考图文件名里带 UTM 边界。
    )
    parser.add_argument(  # 输出目录路径。
        "--out",  # 参数名，命令行中写作 --out xxx。
        default="Result/neu_retrieval_match",  # 默认保存到 Result/neu_retrieval_match。
    )
    parser.add_argument("--patch_size", type=int, default=768)  # 卫星候选窗口边长，单位是像素。
    parser.add_argument("--stride", type=int, default=384)  # 卫星滑窗步长，单位是像素；默认等于 50% 重叠。
    parser.add_argument("--topk", type=int, default=10)  # 粗检索召回率统计使用的 Top-K。
    parser.add_argument(
        "--retrieval_model",
        choices=("dinov2_shared", "dinov3"),
        default="dinov2_shared",
        help="Retrieval backbone. dinov2_shared reuses MINIMA_Roma DINOv2; dinov3 loads Retrieval_Models/DINOv3.",
    )
    parser.add_argument("--retrieval_size", type=int, default=336)  # DINO 检索输入尺寸，query 和 patch 都会 resize 到该尺寸。
    parser.add_argument("--dinov3_weights", default=None, help="Local DINOv3 ViT-L/16 weights path.")
    parser.add_argument("--dinov3_allow_download", action="store_true", help="Allow DINOv3 torch hub to download weights.")
    parser.add_argument("--batch_size", type=int, default=64)  # 卫星 patch 特征提取的 batch size。
    parser.add_argument("--eval_margin_utm", type=float, default=0.0)  # 判断 GT 是否落入候选框时允许的 UTM 边界外扩，单位米。
    parser.add_argument("--num_queries", type=int, default=100)  # 最多随机抽样多少张 query；传 0 表示使用全部 query。
    parser.add_argument("--seed", type=int, default=42)  # 随机抽样 seed，保证多次实验抽到同一批 query。

    parser.add_argument("--grid_rerank", action="store_true")  # 是否启用 UAV/卫星窗口宫格局部一致性重排。
    parser.add_argument("--grid_size", type=int, default=2)  # 每条边的切分数量；2 表示 4 宫格，3 表示 9 宫格。
    parser.add_argument("--grid_top_candidates", type=int, default=10)  # 只对整图检索前 N 个候选做局部重排。
    parser.add_argument("--grid_global_weight", type=float, default=0.6)  # 全局检索分数在局部重排中的权重。
    parser.add_argument("--grid_mean_weight", type=float, default=0.3)  # 局部 patch 平均相似度权重。
    parser.add_argument("--grid_min_weight", type=float, default=0.1)  # 最差局部 patch 相似度权重。

    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")  # 默认优先使用 CUDA，否则使用 CPU。
    args = parser.parse_args()  # argparse.Namespace，解析命令行并返回参数对象。
    if args.grid_size < 1:  # grid_size 会作为除数和循环次数，必须至少为 1。
        parser.error("--grid_size must be >= 1")  # 用 argparse 的错误格式提示用户参数非法。
    if args.grid_top_candidates < 1:  # 至少需要一个候选才能做局部重排。
        parser.error("--grid_top_candidates must be >= 1")  # 用 argparse 的错误格式提示用户参数非法。
    if args.topk < 1:  # Recall@K 的 K 必须为正数。
        parser.error("--topk must be >= 1")  # 用 argparse 的错误格式提示用户参数非法。
    return args  # argparse.Namespace，后续用 args.xxx 访问参数。


def list_images(folder: Path) -> list[Path]:
    """读取目录中的图像文件，并按文件名排序返回 Path 列表。

    参数:
        folder (Path): UAV 查询图像所在目录。

    返回:
        list[Path]: 图像路径列表，每个元素是一张 query 图像的文件路径。

    用法：list_images(Path(args.uav_dir))。
    返回值只包含常见 jpg/jpeg/png 后缀文件，不递归进入子目录。
    """
    if not folder.exists():  # 如果目录不存在，继续运行没有意义。
        raise FileNotFoundError(f"UAV image folder not found: {folder}")  # 直接报错并指出缺失目录。

    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}  # set[str]，允许读取的图像后缀。
    images = []  # list[Path]，保存符合后缀要求的图像路径。
    for p in folder.iterdir():  # 遍历目录下的一级文件和文件夹。
        if p.is_file() and p.suffix in exts:  # 只保留普通文件，并且后缀必须是图像类型。
            images.append(p)  # 把当前图像路径加入列表。
    return sorted(images)  # 排序后返回，保证不抽样时处理顺序稳定。


def parse_query_utm_from_name(path: Path) -> tuple[float, float]:
    """从 UAV 文件名解析 query 中心 UTM 坐标。

    参数:
        path (Path): UAV 查询图像路径，文件名需要包含 @x@y@...@ 形式的坐标。

    返回:
        tuple[float, float]: (query_utm_x, query_utm_y)。

    文件名格式示例：@533830@4623274@153@.png。
    解析后返回 (533830.0, 4623274.0)，分别代表 query 中心的 UTM_X 和 UTM_Y。
    """
    parts = [p for p in path.stem.split("@") if p]  # list[str]，按 @ 切分文件名，并丢掉空字符串。
    if len(parts) < 2:  # 至少需要两个字段才能拿到 x/y。
        raise ValueError(f"Cannot parse query UTM from filename: {path.name}")  # 文件名不符合约定时主动报错。
    return float(parts[0]), float(parts[1])  # 前两个字段就是 query 的 UTM_X 和 UTM_Y。


def parse_ref_bounds_from_name(path: Path) -> tuple[float, float, float, float]:
    """从卫星参考图文件名解析 UTM 边界。

    参数:
        path (Path): 卫星参考大图路径，文件名需要包含 @x_left@y_top@x_right@y_bottom@。

    返回:
        tuple[float, float, float, float]: (x_left, y_top, x_right, y_bottom)。

    文件名格式示例：@533173@4624292@534836@4622650@.jpg。
    返回 (x_left, y_top, x_right, y_bottom)，用于把像素窗口映射成 UTM 矩形。
    """
    parts = [p for p in path.stem.split("@") if p]  # list[str]，按 @ 拆出文件名中的数值字段。
    if len(parts) < 4:  # 参考图边界需要左上 x/y 和右下 x/y 四个数字。
        raise ValueError(f"Cannot parse reference UTM bounds from filename: {path.name}")  # 文件名缺字段时停止运行。
    x_left = float(parts[0])  # 参考图左边界的 UTM_X。
    y_top = float(parts[1])  # 参考图上边界的 UTM_Y。
    x_right = float(parts[2])  # 参考图右边界的 UTM_X。
    y_bottom = float(parts[3])  # 参考图下边界的 UTM_Y。
    return x_left, y_top, x_right, y_bottom  # 返回完整 UTM 包围框。


def pixel_to_utm(row: float, col: float, ref_shape, ref_bounds) -> tuple[float, float]:
    """把参考图像素坐标转换为 UTM 坐标。

    参数:
        row (float): 图像行坐标，向下增大。
        col (float): 图像列坐标，向右增大。
        ref_shape (tuple | list): 参考图 shape，通常是 np.ndarray.shape，至少包含 (height, width)。
        ref_bounds (tuple[float, float, float, float]): 参考图 UTM 边界。

    返回:
        tuple[float, float]: 当前像素点对应的 (UTM_X, UTM_Y)。

    row/col 是图像坐标，row 向下增大，col 向右增大。
    ref_bounds 来自参考图文件名，描述整张参考图左上和右下的物理坐标。
    """
    img_h, img_w = ref_shape[:2]  # 读取参考图像素高宽。
    x_left, y_top, x_right, y_bottom = ref_bounds  # 解包参考图 UTM 边界。
    x = x_left + col / img_w * (x_right - x_left)  # 按列坐标在线性范围内插值得到 UTM_X。
    y = y_top + row / img_h * (y_bottom - y_top)  # 按行坐标在线性范围内插值得到 UTM_Y。
    return x, y  # 返回当前像素点对应的 UTM 坐标。


def window_to_utm_bbox(window, ref_shape, ref_bounds) -> tuple[float, float, float, float]:
    """把一个卫星候选窗口从像素框转换为 UTM 物理框。

    参数:
        window (tuple[int, int, int, int]): 候选窗口，格式为 (row, col, height, width)。
        ref_shape (tuple | list): 参考图 shape，通常是 ref_bgr.shape。
        ref_bounds (tuple[float, float, float, float]): 参考图 UTM 边界。

    返回:
        tuple[float, float, float, float]: 标准 bbox，格式为 (xmin, ymin, xmax, ymax)。

    用法：bbox = window_to_utm_bbox(windows[idx], ref_bgr.shape, ref_bounds)。
    后续 point_in_bbox 会用这个 bbox 判断 query 真值是否落入候选窗口。
    """
    r, c, h, w = window  # window 格式是 (row, col, height, width)。
    x0, y0 = pixel_to_utm(r, c, ref_shape, ref_bounds)  # 窗口左上角像素转 UTM。
    x1, y1 = pixel_to_utm(r + h, c + w, ref_shape, ref_bounds)  # 窗口右下角像素转 UTM。
    xmin, xmax = min(x0, x1), max(x0, x1)  # 兼容 y 或 x 方向可能反向的边界写法。
    ymin, ymax = min(y0, y1), max(y0, y1)  # 得到标准形式的 UTM_Y 最小值和最大值。
    return xmin, ymin, xmax, ymax  # 返回标准 bbox: 左、下、右、上。


def point_in_bbox(x: float, y: float, bbox, margin: float = 0.0):
    """判断一个 UTM 点是否落在候选 UTM 框内。

    参数:
        x (float): 待判断点的 UTM_X。
        y (float): 待判断点的 UTM_Y。
        bbox (tuple[float, float, float, float]): 候选框，格式为 (xmin, ymin, xmax, ymax)。
        margin (float): bbox 外扩距离，单位与 UTM 坐标一致，通常是米。

    返回:
        bool: True 表示点落在 bbox 内或 margin 外扩范围内。

    margin 会把候选框四周向外扩展，适合做宽松 recall 评估。
    """
    xmin, ymin, xmax, ymax = bbox  # 解包候选框边界。
    return (  # 返回 True 表示 query 真值被当前候选窗口覆盖。
        xmin - margin <= x <= xmax + margin  # UTM_X 必须落在左右边界内。
        and ymin - margin <= y <= ymax + margin  # UTM_Y 必须落在上下边界内。
    )


def find_gt_hit_rank(query_x, query_y, ranked_indices, windows, ref_shape, ref_bounds, margin=0.0):
    """返回第一个覆盖 query 真值位置的候选排名。

    参数:
        query_x (float): query 真值中心 UTM_X。
        query_y (float): query 真值中心 UTM_Y。
        ranked_indices (list[int] | np.ndarray): 已排序候选下标，元素指向 windows。
        windows (list[tuple[int, int, int, int]]): 所有卫星候选窗口。
        ref_shape (tuple | list): 参考图 shape。
        ref_bounds (tuple[float, float, float, float]): 参考图 UTM 边界。
        margin (float): 命中判断时的 UTM 容差。

    返回:
        int | None: 第一个命中候选的 1-based 排名；没有命中则返回 None。

    ranked_indices 必须已经按检索分数从高到低排序。
    返回 None 表示传入的 Top-K 候选里没有任何窗口命中真值。
    """
    for rank, idx in enumerate(ranked_indices, start=1):  # 从排名 1 开始遍历候选下标。
        bbox = window_to_utm_bbox(windows[idx], ref_shape, ref_bounds)  # 把当前像素窗口转换为 UTM 框。
        if point_in_bbox(query_x, query_y, bbox, margin=margin):  # 判断 query 真值点是否落在该 UTM 框内。
            return rank  # 返回第一个命中的排名。
    return None  # 没有命中时返回 None。


def generate_windows(h: int, w: int, patch: int, stride: int):
    """在卫星参考图上生成固定尺寸滑窗。

    参数:
        h (int): 参考图高度，单位像素。
        w (int): 参考图宽度，单位像素。
        patch (int): 正方形候选窗口边长，单位像素。
        stride (int): 滑窗步长，单位像素。

    返回:
        list[tuple[int, int, int, int]]: 每个元素是 (row, col, height, width)。

    输入 h/w 是参考图像素高宽，patch 是窗口边长，stride 是窗口步长。
    返回 windows，每个元素是 (row, col, patch, patch)。
    """
    if patch <= 0:  # patch 必须是正数。
        raise ValueError(f"patch size must be positive, got {patch}.")  # 参数非法时提示具体值。
    if stride <= 0:  # stride 必须是正数。
        raise ValueError(f"stride must be positive, got {stride}.")  # 参数非法时提示具体值。
    if h < patch or w < patch:  # 参考图必须能放下至少一个 patch。
        raise ValueError(f"Image size {h}&{w} must be larger than patch size {patch}.")  # 图太小时无法滑窗。

    rows = list(range(0, h - patch + 1, stride))  # list[int]，按步长生成所有窗口 row 起点。
    cols = list(range(0, w - patch + 1, stride))  # list[int]，按步长生成所有窗口 col 起点。

    if rows[-1] != h - patch:  # 如果最后一个窗口没有贴住下边界。
        rows.append(h - patch)  # 补一个贴住下边界的窗口，避免底部漏覆盖。
    if cols[-1] != w - patch:  # 如果最后一个窗口没有贴住右边界。
        cols.append(w - patch)  # 补一个贴住右边界的窗口，避免右侧漏覆盖。

    windows = []  # list[tuple[int, int, int, int]]，保存所有窗口。
    for r in rows:  # 遍历所有 row 起点。
        for c in cols:  # 遍历所有 col 起点。
            windows.append((r, c, patch, patch))  # 记录一个固定大小的候选窗口。
    return windows  # 返回完整滑窗列表。


def center_square_crop_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """从 BGR 图像中心裁出最大正方形。

    参数:
        img_bgr (np.ndarray): OpenCV 读取的 BGR 图像，shape 为 H x W x 3。

    返回:
        np.ndarray: 中心正方形图像，shape 为 S x S x 3。

    检索模型输入是固定正方形尺寸，该函数先去掉长边多余区域，避免 resize 时拉伸比例。
    """
    h, w = img_bgr.shape[:2]  # 读取图像高宽。
    side = min(h, w)  # 正方形边长取短边，保证裁剪不越界。
    r0 = (h - side) // 2  # 正方形上边界，使裁剪区域居中。
    c0 = (w - side) // 2  # 正方形左边界，使裁剪区域居中。
    return img_bgr[r0:r0 + side, c0:c0 + side]  # 返回中心正方形图像。


def bgr_to_tensor(img_bgr: np.ndarray, transform, size: int) -> torch.Tensor:
    """把 OpenCV BGR 图像转换为 DINO 输入 tensor。

    参数:
        img_bgr (np.ndarray): OpenCV BGR 图像，shape 为 H x W x 3。
        transform (callable): DINO 图像预处理函数，输入 PIL.Image，输出 torch.Tensor。
        size (int): resize 后输入模型的边长。

    返回:
        torch.Tensor: 预处理后的图像 tensor，shape 通常为 3 x size x size。

    输入会先从 BGR 转为 RGB，再 resize 到 size x size，最后交给项目里的 transform。
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # OpenCV 读入是 BGR，PIL/transform 期望 RGB。
    img_rgb = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)  # 统一到检索模型输入尺寸。
    pil_img = Image.fromarray(img_rgb)  # 转成 PIL Image，匹配 transform 的输入类型。
    tensor = transform(pil_img)  # 应用 DINOv2 预处理，通常包含 ToTensor 和 normalize。
    return tensor  # 返回形状通常为 C x H x W 的 tensor。


@torch.inference_mode()
def extract_query_feature(model, transform, img_bgr, size, device):
    """提取单张 UAV 查询图的全局检索特征。

    参数:
        model (torch.nn.Module): DINO 检索 wrapper，输入 batch tensor，输出全局特征。
        transform (callable): DINO 图像预处理函数。
        img_bgr (np.ndarray): UAV query 图像，shape 为 H x W x 3。
        size (int): 检索模型输入边长。
        device (str): 推理设备，例如 "cuda" 或 "cpu"。

    返回:
        torch.Tensor: shape 为 1 x D 的归一化 query 特征。

    返回形状为 1 x D 的 L2 归一化特征；后续与卫星 patch 特征做内积得到相似度。
    """
    crop = center_square_crop_bgr(img_bgr)  # 查询图先做中心正方形裁剪，和卫星 patch 输入形式一致。
    tensor = bgr_to_tensor(crop, transform, size)  # 转成 DINOv2 输入 tensor。
    tensor = tensor.unsqueeze(0).to(device)  # 增加 batch 维度，并移动到 CPU/GPU。
    use_amp = str(device).startswith("cuda")  # CUDA 上启用自动混合精度以节省显存和时间。
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):  # 推理时可用 AMP，CPU 时 disabled。
        feat = model(tensor)  # 模型输出 query 的全局描述子。
    feat = F.normalize(feat.float(), dim=-1)  # L2 归一化后，内积可视为余弦相似度。
    return feat  # torch.Tensor，shape 为 1 x D。


def split_grid_bgr(img_bgr: np.ndarray, grid_size: int):
    """把一张 BGR 图像均匀切成 grid_size x grid_size 个子块。

    参数:
        img_bgr (np.ndarray): 输入图像，shape 为 H x W x 3。
        grid_size (int): 每条边的切分数量；2 会得到 4 个子块，3 会得到 9 个子块。

    返回:
        list[np.ndarray]: 子图列表，顺序为从上到下、从左到右；每个元素是一个 BGR 子图。
    """
    h, w = img_bgr.shape[:2]  # int, int，输入图像高宽。
    parts = []  # list[np.ndarray]，保存每个宫格子图。

    for gr in range(grid_size):  # gr 是宫格行号，范围为 0 到 grid_size-1。
        r0 = int(round(gr * h / grid_size))  # 当前宫格行的上边界；按比例把整图高度切成 grid_size 份。
        r1 = int(round((gr + 1) * h / grid_size))  # 当前宫格行的下边界；gr+1 表示下一条水平分割线。

        for gc in range(grid_size):  # gc 是宫格列号，范围为 0 到 grid_size-1。
            c0 = int(round(gc * w / grid_size))  # 当前宫格列的左边界。
            c1 = int(round((gc + 1) * w / grid_size))  # 当前宫格列的右边界。
            parts.append(img_bgr[r0:r1, c0:c1])  # np.ndarray，裁出当前宫格子图并按空间顺序保存。

    return parts  # list[np.ndarray]，长度为 grid_size * grid_size。
    
@torch.inference_mode()
def extract_grid_features(model, transform, img_bgr, grid_size, size, device):
    """提取一张图像各个宫格子块的 DINOv2 特征。

    返回:
        torch.Tensor: shape 为 G x D，G=grid_size*grid_size，D 是特征维度。
    """
    crop = center_square_crop_bgr(img_bgr)  # np.ndarray，先裁成正方形，保证行列切分和检索输入一致。
    parts = split_grid_bgr(crop, grid_size)  # list[np.ndarray]，宫格子图列表。

    batch = []  # list[torch.Tensor]，每个元素是一个宫格子图的模型输入。
    for part in parts:  # 逐个处理宫格子图。
        tensor = bgr_to_tensor(part, transform, size)  # torch.Tensor，shape 为 3 x size x size。
        batch.append(tensor)  # 加入 batch 列表。

    batch = torch.stack(batch, dim=0).to(device)  # torch.Tensor，shape 为 G x 3 x size x size。
    use_amp = str(device).startswith("cuda")  # bool，CUDA 上启用混合精度。

    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        feat = model(batch)  # torch.Tensor，shape 为 G x D。

    feat = F.normalize(feat.float(), dim=-1)  # torch.Tensor，shape 为 G x D，L2 归一化后可做余弦相似度。
    return feat.cpu()  # torch.Tensor，放回 CPU，便于和其他特征计算。

@torch.inference_mode()
def compute_grid_rerank_scores(
    model,
    transform,
    query_grid_feats,
    ref_bgr,
    windows,
    candidate_indices,
    retrieval_size,
    grid_size,
    device,  
):
    """计算整图检索 Top-N 候选的宫格局部一致性分数。

    返回:
        dict[int, dict[str, float]]: key 是窗口下标，value 记录 mean/min/max 局部相似度。
    """
    stats = {}  # dict[int, dict[str, float]]，保存每个候选的宫格统计分数。

    for idx in tqdm(candidate_indices, desc="Grid rerank", leave=False):  # idx 是 windows 中的候选窗口下标。
        r, c, h, w = windows[idx]  # tuple[int,int,int,int]，候选窗口像素框。
        patch = ref_bgr[r:r + h, c:c + w]  # np.ndarray，候选卫星 patch。

        ref_grid_feats = extract_grid_features(
            model,
            transform,
            patch,
            grid_size,
            retrieval_size,
            device,
        )  # torch.Tensor，shape 为 G x D，候选卫星 patch 的宫格特征。

        local_scores = (ref_grid_feats * query_grid_feats).sum(dim=-1).numpy()  # np.ndarray，shape 为 G，逐宫格余弦相似度。

        stats[idx] = {
            "grid_mean_score": float(np.mean(local_scores)),
            "grid_min_score": float(np.min(local_scores)),
            "grid_max_score": float(np.max(local_scores)),
        }

    return stats
    

@torch.inference_mode()
def extract_patch_features(model, transform, ref_bgr, windows, size, batch_size, device):
    """批量提取所有卫星候选 patch 的全局检索特征。

    参数:
        model (torch.nn.Module): DINOv2 检索 wrapper。
        transform (callable): DINOv2 图像预处理函数。
        ref_bgr (np.ndarray): 卫星参考大图，shape 为 H x W x 3。
        windows (list[tuple[int, int, int, int]]): 候选窗口列表，每个元素是 (row, col, height, width)。
        size (int): 检索模型输入边长。
        batch_size (int): 每次送入模型的卫星 patch 数量。
        device (str): 推理设备，例如 "cuda" 或 "cpu"。

    返回:
        torch.Tensor: shape 为 N x D 的卫星 patch 特征矩阵，N=len(windows)。

    该函数通常只在脚本启动后运行一次，因为参考图和滑窗固定。
    返回形状为 N x D 的特征矩阵，N 是候选窗口数量。
    """
    feats = []  # list[torch.Tensor]，每个元素是一个 batch 的卫星 patch 特征，shape 为 B x D。
    for start in tqdm(range(0, len(windows), batch_size), desc="Satellite patch features"):  # 分 batch 遍历窗口，避免一次性占满显存。
        batch_windows = windows[start:start + batch_size]  # list[tuple[int,int,int,int]]，当前 batch 的窗口列表。
        batch = []  # list[torch.Tensor]，保存当前 batch 的输入图像 tensor。
        for r, c, h, w in batch_windows:  # 逐个取出候选窗口位置和尺寸。
            patch = ref_bgr[r:r + h, c:c + w]  # np.ndarray，shape 为 h x w x 3，从参考大图裁出的候选 patch。
            tensor = bgr_to_tensor(patch, transform, size)  # torch.Tensor，shape 为 3 x size x size。
            batch.append(tensor)  # 加入当前 batch。
        batch = torch.stack(batch, dim=0).to(device)  # torch.Tensor，shape 为 B x 3 x size x size。
        use_amp = str(device).startswith("cuda")  # CUDA 上启用 AMP。
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):  # 推理时不需要梯度，外层 inference_mode 已关闭梯度。
            feat = model(batch)  # torch.Tensor，shape 为 B x D，当前 batch 的卫星 patch 描述子。
        feat = F.normalize(feat.float(), dim=-1)  # torch.Tensor，shape 为 B x D，归一化到单位长度。
        feats.append(feat.cpu())  # 放回 CPU，避免所有 patch 特征长期占用 GPU 显存。
    return torch.cat(feats, dim=0)  # 拼成 N x D 的完整特征矩阵。


def draw_retrieval_overview(ref_bgr, windows, ranked_indices, scores, save_path, best_idx=None):
    """在参考大图上画出 Top-K 检索窗口。

    参数:
        ref_bgr (np.ndarray): 卫星参考大图，shape 为 H x W x 3。
        windows (list[tuple[int, int, int, int]]): 所有候选窗口。
        ranked_indices (list[int] | np.ndarray): 要绘制的候选下标，通常是 Top-K。
        scores (np.ndarray): shape 为 N 的检索分数数组，N=len(windows)。
        save_path (Path | str): 输出可视化图路径。
        best_idx (int | None): 最终 best patch 的窗口下标；为 None 时不画红框。

    返回:
        None: 函数只保存图片，不返回数据。

    黄色框表示检索 Top-K 候选，红色框表示最终 best patch。
    该图用于快速检查检索结果是否集中在合理区域。
    """
    vis = ref_bgr.copy()  # np.ndarray，参考图副本，避免在原图上直接绘制。
    for rank, idx in enumerate(ranked_indices):  # 按检索排名遍历要可视化的候选。
        r, c, h, w = windows[idx]  # 取出候选窗口像素框。
        if idx == best_idx:  # 如果该候选是最终被 MINIMA 匹配选择的 best patch。
            color = (0, 0, 255)  # best patch 用红色。
            thickness = 4  # best patch 线条更粗。
        else:  # 其他 Top-K 检索候选。
            color = (0, 255, 255)  # 普通候选用黄色。
            thickness = 2  # 普通候选线条较细。
        cv2.rectangle(vis, (c, r), (c + w, r + h), color, thickness)  # 在参考图上画候选框。
        text = f"R{rank + 1}:{scores[idx]:.3f}"  # 标注候选排名和检索分数。
        cv2.putText(  # 把文字写在候选框左上角附近。
            vis,  # 要绘制的图像。
            text,  # 显示的文本。
            (c + 8, r + 28),  # 文本左下角像素位置。
            cv2.FONT_HERSHEY_SIMPLEX,  # OpenCV 内置字体。
            0.8,  # 字号。
            color,  # 字体颜色与框颜色一致。
            2,  # 字体线宽。
            cv2.LINE_AA,  # 抗锯齿绘制。
        )
    cv2.imwrite(str(save_path), vis)  # 保存检索 overview 图。


def main():
    """脚本主入口。

    主函数负责组织完整实验：解析参数、准备数据、提取特征、检索排序、精匹配、统计指标和保存结果。
    """
    args = parse_args()  # argparse.Namespace，读取命令行参数。

    out_dir = Path(args.out)  # Path，把输出目录字符串转为 Path。
    out_dir.mkdir(parents=True, exist_ok=True)  # 创建输出目录，已存在时不报错。

    uav_paths = list_images(Path(args.uav_dir))  # list[Path]，读取 query 图像列表。
    if not uav_paths:  # 如果目录中没有图像。
        raise FileNotFoundError(f"No query images found in {args.uav_dir}")  # 直接报错，避免后面除以 0。

    if args.num_queries > 0 and len(uav_paths) > args.num_queries:  # 如果需要抽样，并且图像数量超过抽样上限。
        rng = random.Random(args.seed)  # 用固定 seed 创建局部随机数生成器。
        uav_paths = sorted(rng.sample(uav_paths, args.num_queries))  # 可复现地随机抽样，并重新排序保证输出稳定。
        print(  # 打印抽样信息，方便确认实验规模。
            f"[INFO] Randomly sampled {args.num_queries} query images "
            f"with seed={args.seed}"
        )
    elif args.num_queries > 0:  # 如果设置了 num_queries，但图像总数本来就不超过该值。
        print(  # 说明本次会使用全部图像。
            f"[INFO] Query images fewer than or equal to num_queries="
            f"{args.num_queries}; using all {len(uav_paths)} images"
        )

    ref_bgr = cv2.imread(args.ref, cv2.IMREAD_COLOR)  # np.ndarray | None，读取卫星参考大图，成功时 shape 为 H x W x 3。
    if ref_bgr is None:  # OpenCV 读取失败时会返回 None。
        raise FileNotFoundError(f"Cannot read reference image: {args.ref}")  # 报错并给出路径。

    ref_bounds = parse_ref_bounds_from_name(Path(args.ref))  # tuple[float,float,float,float]，从参考图文件名解析 UTM 边界。
    h_ref, w_ref = ref_bgr.shape[:2]  # tuple[int,int]，获取参考图像素高宽。
    windows = generate_windows(h_ref, w_ref, args.patch_size, args.stride)  # list[tuple[int,int,int,int]]，生成所有卫星候选滑窗。

    print(f"[INFO] Reference image: {args.ref}, shape={ref_bgr.shape}")  # 打印参考图路径和尺寸。
    print(f"[INFO] Reference UTM bounds: {ref_bounds}")  # 打印参考图 UTM 边界。
    print(f"[INFO] Sliding windows: {len(windows)}")  # 打印候选窗口数量。
    print(f"[INFO] Query images: {len(uav_paths)}")  # 打印将处理的 query 数量。

    print("[INFO] Initializing MINIMA_Roma backbone provider...")  # 提示开始初始化共享 backbone 来源。
    matcher = MINIMA_Init("MINIMA_Roma")  # MINIMA_Roma 模型对象，这里只取它内部的 DINOv2 backbone 做检索。

    print("[INFO] Initializing shared DINOv2 retrieval wrapper...")  # 提示开始初始化检索模型。
    dinov2_backbone = matcher.model.encoder.dinov2_vitl14[0]  # torch.nn.Module，MINIMA_Roma 内部的 DINOv2 backbone。
    retrieval_model = get_MINIMA_Roma_DINOv2_model(dinov2_backbone)  # torch.nn.Module，输出全局检索特征的 wrapper。
    retrieval_model = retrieval_model.to(args.device).eval()  # 移动到目标设备并设置为 eval 模式。
    transform = get_MINIMA_Roma_DINOv2_transform(resize_size=args.retrieval_size)  # callable，输入 PIL.Image，输出 torch.Tensor。

    print("[INFO] Extracting satellite patch features once...")  # 提示开始预提取参考图 patch 特征。
    patch_feats = extract_patch_features(  # torch.Tensor，shape 为 N x D；参考图不随 query 改变，所以所有 patch 特征只需计算一次。
        retrieval_model,  # DINOv2 检索 wrapper。
        transform,  # 图像预处理 transform。
        ref_bgr,  # 卫星参考大图。
        windows,  # 所有候选滑窗。
        args.retrieval_size,  # 检索输入尺寸。
        args.batch_size,  # 批量大小。
        args.device,  # 运行设备。
    )

    summary_rows = []  # list[dict[str, object]]，每个 query、每个检索候选的详细记录，最终写入 summary.csv。
    query_eval_rows = []  # list[dict[str, object]]，每张 query 的召回结果，最终写入 query_recall.csv。
    num_eval = 0  # int，实际成功读取并参与评估的 query 数量。
    retrieval_hit_count_at1 = 0  # int，粗检索 Top-1 命中次数。
    retrieval_hit_count_at5 = 0  # int，粗检索 Top-5 命中次数。
    retrieval_hit_count = 0  # int，粗检索 Top-K 命中次数，K=args.topk。

    for uav_path in uav_paths:  # 逐张处理 UAV query。
        print(f"\n[QUERY] {uav_path.name}")  # 打印当前 query 文件名。

        query_bgr = cv2.imread(str(uav_path), cv2.IMREAD_COLOR)  # np.ndarray | None，读取当前 UAV query 图像，成功时 shape 为 H x W x 3。
        if query_bgr is None:  # 如果当前图像损坏或路径不可读。
            print(f"[WARN] skip unreadable image: {uav_path}")  # 打印警告。
            continue  # 跳过当前 query，继续下一张。

        query_feat = extract_query_feature(  # torch.Tensor，shape 为 1 x D，提取当前 query 的全局检索特征。
            retrieval_model,  # DINOv2 检索 wrapper。
            transform,  # 图像预处理 transform。
            query_bgr,  # 当前 UAV 图像。
            args.retrieval_size,  # 检索输入尺寸。
            args.device,  # 运行设备。
        ).cpu()  # 放到 CPU，方便与 patch_feats 做矩阵乘法。

        global_scores = (patch_feats @ query_feat.squeeze(0)).numpy()  # np.ndarray，shape 为 N，原始整图检索分数。
        scores = global_scores.copy()  # np.ndarray，shape 为 N，最终用于展示/CSV 的检索分数；默认等于整图分数。
        grid_stats = {}  # dict[int, dict[str,float]]，只记录参与宫格重排候选的局部分数。

        if args.grid_rerank:
            global_ranked = np.argsort(global_scores)[::-1]  # np.ndarray，shape 为 N 的降序排列的索引数组。先将数组中的分数进行“从小到大（升序）排序，并返回对应元素在原数组中的原始下标（索引值）”，然后在对数组进行翻转，变成从大到小（降序）排列。
            rerank_count = min(args.grid_top_candidates, len(global_ranked))  # int，实际参与宫格重排的候选数。
            rerank_candidates = global_ranked[:rerank_count].tolist()  # list[int]，只对整图 Top-N 做局部重排。对numpy数组进行切片时，返回的只是原数组的一个视图，他们共享同一块内存；而调用tolist会在内存中创建一份全新的、独立的python对象，后续对这个列表的修改不会影响到原始的numpy数组。
            remaining_ranked = global_ranked[rerank_count:]  # np.ndarray，Top-N 之外保留原始整图排序。

            query_grid_feats = extract_grid_features(
                retrieval_model,
                transform,
                query_bgr,
                args.grid_size,
                args.retrieval_size,
                args.device,
            )  # torch.Tensor，shape 为 G x D，query 宫格特征。

            grid_stats = compute_grid_rerank_scores(
                retrieval_model,
                transform,
                query_grid_feats,
                ref_bgr,
                windows,
                rerank_candidates,
                args.retrieval_size,
                args.grid_size,
                args.device,
            )  # dict[int, dict[str,float]]，Top-N 候选的宫格统计分数。

            for idx in rerank_candidates:
                s = grid_stats[idx]  # dict[str,float]，当前候选的宫格 mean/min/max 分数。
                scores[idx] = (  # 只更新 Top-N 候选的最终展示分数。
                    args.grid_global_weight * float(global_scores[idx])
                    + args.grid_mean_weight * s["grid_mean_score"]
                    + args.grid_min_weight * s["grid_min_score"]
                )

            reranked_top = sorted(rerank_candidates, key=lambda i: scores[i], reverse=True)  # list[int]，Top-N 内部按融合分数重排。
            ranked = np.array(reranked_top + remaining_ranked.tolist(), dtype=np.int64)  # np.ndarray，Top-N 重排后接上其余原始排序。
        else:
            ranked = np.argsort(scores)[::-1]  # np.ndarray，未启用宫格重排时按整图检索分数排序。

        retrieve_indices_at1 = ranked[:1].tolist()  # list[int]，粗检索 Top-1 候选下标。
        retrieve_indices_at5 = ranked[:5].tolist()  # list[int]，粗检索 Top-5 候选下标。
        retrieve_indices = ranked[:args.topk].tolist()  # list[int]，粗检索 Top-K 候选下标。

        query_x, query_y = parse_query_utm_from_name(uav_path)  # tuple[float,float] 解包，从 query 文件名读取真实 UTM 中心。
        hit_rank_at1 = find_gt_hit_rank(  # 判断 Top-1 是否包含 query 真值。
            query_x,  # query 真值 UTM_X。
            query_y,  # query 真值 UTM_Y。
            retrieve_indices_at1,  # 只检查 Top-1。
            windows,  # 所有候选窗口。
            ref_bgr.shape,  # 参考图像素尺寸。
            ref_bounds,  # 参考图 UTM 边界。
            margin=args.eval_margin_utm,  # 物理坐标容差。
        )
        hit_rank_at5 = find_gt_hit_rank(  # 判断 Top-5 内第几个候选命中真值。
            query_x,  # query 真值 UTM_X。
            query_y,  # query 真值 UTM_Y。
            retrieve_indices_at5,  # 只检查 Top-5。
            windows,  # 所有候选窗口。
            ref_bgr.shape,  # 参考图像素尺寸。
            ref_bounds,  # 参考图 UTM 边界。
            margin=args.eval_margin_utm,  # 物理坐标容差。
        )
        hit_rank_topk = find_gt_hit_rank(  # 判断 Top-K 内第几个候选命中真值。
            query_x,  # query 真值 UTM_X。
            query_y,  # query 真值 UTM_Y。
            retrieve_indices,  # 检查 args.topk 个候选。
            windows,  # 所有候选窗口。
            ref_bgr.shape,  # 参考图像素尺寸。
            ref_bounds,  # 参考图 UTM 边界。
            margin=args.eval_margin_utm,  # 物理坐标容差。
        )
        retrieval_hit_at1 = hit_rank_at1 is not None  # True 表示 Top-1 检索命中。
        retrieval_hit_at5 = hit_rank_at5 is not None  # True 表示 Top-5 检索命中。
        retrieval_hit_topk = hit_rank_topk is not None  # True 表示 Top-K 检索命中。
        num_eval += 1  # 当前 query 成功参与评估。
        retrieval_hit_count_at1 += int(retrieval_hit_at1)  # 累加 Top-1 命中数。
        retrieval_hit_count_at5 += int(retrieval_hit_at5)  # 累加 Top-5 命中数。
        retrieval_hit_count += int(retrieval_hit_topk)  # 累加 Top-K 命中数。

        q_out = out_dir / uav_path.stem  # Path，当前 query 的输出子目录。
        q_out.mkdir(parents=True, exist_ok=True)  # 创建 query 输出目录。
        cv2.imwrite(str(q_out / "query.jpg"), query_bgr)  # 保存原始 query 图，方便人工检查。

        top1_idx = retrieve_indices_at1[0] if retrieve_indices_at1 else None  # int | None，检索第一名候选下标。
        for rank, idx in enumerate(retrieve_indices, start=1):  # 遍历 Top-K 检索候选。
            r, c, ph, pw = windows[idx]  # tuple[int,int,int,int] 解包，取出候选窗口像素位置和尺寸。
            patch = ref_bgr[r:r + ph, c:c + pw]  # np.ndarray，当前候选 patch，shape 为 ph x pw x 3。
            candidate_bbox = window_to_utm_bbox(windows[idx], ref_bgr.shape, ref_bounds)  # tuple[float,float,float,float]，当前候选窗口对应的 UTM 框。
            candidate_gt_hit = point_in_bbox(  # 判断当前候选是否真正覆盖 query 真值。
                query_x,  # query 真值 UTM_X。
                query_y,  # query 真值 UTM_Y。
                candidate_bbox,  # 当前候选的 UTM 框。
                margin=args.eval_margin_utm,  # 物理坐标容差。
            )

            row = {  # dict[str, object]，当前 query 和当前候选的一行详细结果。
                "query": uav_path.name,  # query 文件名。
                "query_utm_x": query_x,  # query 真值 UTM_X。
                "query_utm_y": query_y,  # query 真值 UTM_Y。
                "rank": rank,  # 当前候选在检索 Top-K 中的排名。
                "window_index": idx,  # 当前候选在 windows 列表中的下标。
                "score": float(scores[idx]),  # 当前候选的 DINOv2 检索相似度。
                "global_score": float(global_scores[idx]),
                "grid_mean_score": grid_stats.get(idx, {}).get("grid_mean_score", None),
                "grid_min_score": grid_stats.get(idx, {}).get("grid_min_score", None),
                "grid_max_score": grid_stats.get(idx, {}).get("grid_max_score", None),
                "grid_rerank": args.grid_rerank,
                "row": r,  # 当前候选窗口左上角 row。
                "col": c,  # 当前候选窗口左上角 col。
                "height": ph,  # 当前候选窗口高度。
                "width": pw,  # 当前候选窗口宽度。
                "candidate_utm_xmin": candidate_bbox[0],  # 当前候选 UTM_X 最小值。
                "candidate_utm_ymin": candidate_bbox[1],  # 当前候选 UTM_Y 最小值。
                "candidate_utm_xmax": candidate_bbox[2],  # 当前候选 UTM_X 最大值。
                "candidate_utm_ymax": candidate_bbox[3],  # 当前候选 UTM_Y 最大值。
                "candidate_gt_hit": candidate_gt_hit,  # 当前候选是否覆盖 query 真值。
                "retrieval_hit_at_1": retrieval_hit_at1,  # 当前 query 的 Top-1 检索是否命中。
                "retrieval_hit_rank_at_1": hit_rank_at1,  # Top-1 命中排名，命中时必为 1。
                "retrieval_hit_at_5": retrieval_hit_at5,  # 当前 query 的 Top-5 检索是否命中。
                "retrieval_hit_rank_at_5": hit_rank_at5,  # Top-5 内第几个候选命中。
                f"retrieval_hit_at_{args.topk}": retrieval_hit_topk,  # 当前 query 的 Top-K 检索是否命中。
                f"retrieval_hit_rank_at_{args.topk}": hit_rank_topk,  # Top-K 内第几个候选命中。
            }
            summary_rows.append(row)  # 将当前候选记录加入总表。

            cv2.imwrite(str(q_out / f"rank{rank:02d}_patch.jpg"), patch)  # 保存当前候选 patch 图像。

        if top1_idx is not None:
            r, c, ph, pw = windows[top1_idx]  # 检索第一名窗口坐标。
            cv2.imwrite(str(q_out / "top1_patch.jpg"), ref_bgr[r:r + ph, c:c + pw])  # 保存检索第一名 patch。
            draw_retrieval_overview(  # 保存当前 query 的检索结果可视化。
                ref_bgr,  # 参考大图。
                windows,  # 所有窗口。
                retrieve_indices,  # 用于展示的 Top-K 检索候选。
                scores,  # 检索分数数组。
                q_out / "retrieval_overview.jpg",  # 输出图片路径。
                best_idx=top1_idx,  # 用红框标出检索 Top-1。
            )
            print(
                "[TOP1] "
                f"score={scores[top1_idx]:.4f} "
                f"hit={retrieval_hit_at1} "
                f"box=(row={r}, col={c}, h={ph}, w={pw})"
            )

        query_eval_rows.append({  # 保存当前 query 级别的召回和最终结果。
            "query": uav_path.name,  # query 文件名。
            "query_utm_x": query_x,  # query 真值 UTM_X。
            "query_utm_y": query_y,  # query 真值 UTM_Y。
            "retrieval_hit_at_1": retrieval_hit_at1,  # Top-1 检索是否命中。
            "retrieval_hit_rank_at_1": hit_rank_at1,  # Top-1 命中排名。
            "retrieval_hit_at_5": retrieval_hit_at5,  # Top-5 检索是否命中。
            "retrieval_hit_rank_at_5": hit_rank_at5,  # Top-5 命中排名。
            "retrieval_topk": args.topk,  # 本次 Top-K 的 K 值。
            "retrieval_hit": retrieval_hit_topk,  # Top-K 检索是否命中。
            "retrieval_hit_rank": hit_rank_topk,  # Top-K 命中排名。
        })

        print(  # 打印当前 query 后的运行中召回信息。
            f"[RECALL] retrieval_hit@1={retrieval_hit_at1} "
            f"retrieval_hit@5={retrieval_hit_at5} "
            f"retrieval_hit@{args.topk}={retrieval_hit_topk} "
            f"retrieval_hit_rank={hit_rank_topk} "
            f"running_retrieval_recall@{args.topk}={retrieval_hit_count / num_eval:.4f}"
        )

    if summary_rows:  # 只要有候选级记录，就保存 summary.csv。
        csv_path = out_dir / "summary.csv"  # 候选级结果 CSV 路径。
        with open(csv_path, "w", newline="", encoding="utf-8") as f:  # 打开 CSV 输出文件。
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))  # 按第一行字典的键确定列顺序。
            writer.writeheader()  # 写入表头。
            writer.writerows(summary_rows)  # 写入所有候选记录。
        print(f"\n[INFO] Summary saved to: {csv_path}")  # 打印保存位置。

    if query_eval_rows:  # 只要有 query 级记录，就保存 query_recall.csv 和 metrics_summary.csv。
        eval_csv_path = out_dir / "query_recall.csv"  # query 级召回 CSV 路径。
        with open(eval_csv_path, "w", newline="", encoding="utf-8") as f:  # 打开 query 级 CSV 文件。
            writer = csv.DictWriter(f, fieldnames=list(query_eval_rows[0].keys()))  # 按第一行字典的键确定列顺序。
            writer.writeheader()  # 写入表头。
            writer.writerows(query_eval_rows)  # 写入所有 query 记录。

        retrieval_recall_at1 = retrieval_hit_count_at1 / num_eval if num_eval > 0 else 0.0  # float，Top-1 检索召回率。
        retrieval_recall_at5 = retrieval_hit_count_at5 / num_eval if num_eval > 0 else 0.0  # float，Top-5 检索召回率。
        retrieval_recall_topk = retrieval_hit_count / num_eval if num_eval > 0 else 0.0  # float，Top-K 检索召回率。

        metrics_csv_path = out_dir / "metrics_summary.csv"  # Path，整体指标 CSV 路径。
        metric_rows = [  # list[dict[str, object]]，用统一表格记录多个指标，方便后续画图或汇总。
            {
                "metric": "retrieval_recall_at_1",  # 指标名：粗检索 Recall@1。
                "value": retrieval_recall_at1,  # 指标值。
                "numerator": retrieval_hit_count_at1,  # Top-1 命中数量。
                "denominator": num_eval,  # 参与评估的 query 数。
                "topk": 1,  # 指标对应的 K。
                "eval_margin_utm": args.eval_margin_utm,  # 当前 UTM 容差。
            },
            {
                "metric": "retrieval_recall_at_5",  # 指标名：粗检索 Recall@5。
                "value": retrieval_recall_at5,  # 指标值。
                "numerator": retrieval_hit_count_at5,  # Top-5 命中数量。
                "denominator": num_eval,  # 参与评估的 query 数。
                "topk": 5,  # 指标对应的 K。
                "eval_margin_utm": args.eval_margin_utm,  # 当前 UTM 容差。
            },
            {
                "metric": f"retrieval_recall_at_{args.topk}",  # 指标名：用户指定 Top-K 的粗检索召回率。
                "value": retrieval_recall_topk,  # 指标值。
                "numerator": retrieval_hit_count,  # Top-K 命中数量。
                "denominator": num_eval,  # 参与评估的 query 数。
                "topk": args.topk,  # 指标对应的 K。
                "eval_margin_utm": args.eval_margin_utm,  # 当前 UTM 容差。
            },
        ]

        with open(metrics_csv_path, "w", newline="", encoding="utf-8") as f:  # 打开整体指标 CSV。
            writer = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))  # 按指标字典键确定列顺序。
            writer.writeheader()  # 写入表头。
            writer.writerows(metric_rows)  # 写入所有指标行。

        print(f"[INFO] Query recall saved to: {eval_csv_path}")  # 打印 query 级结果路径。
        print(f"[INFO] Metric summary saved to: {metrics_csv_path}")  # 打印整体指标路径。
        print(  # 在终端打印粗检索 Recall@1。
            f"[METRIC] Retrieval Recall@1: "
            f"{retrieval_hit_count_at1}/{num_eval} = {retrieval_recall_at1:.4f}"
        )
        print(  # 在终端打印粗检索 Recall@5。
            f"[METRIC] Retrieval Recall@5: "
            f"{retrieval_hit_count_at5}/{num_eval} = {retrieval_recall_at5:.4f}"
        )
        print(  # 在终端打印粗检索 Recall@K。
            f"[METRIC] Retrieval Recall@{args.topk} (diagnostic): "
            f"{retrieval_hit_count}/{num_eval} = {retrieval_recall_topk:.4f}"
        )


if __name__ == "__main__":  # 只有直接运行该脚本时才执行 main，作为模块 import 时不会自动跑实验。
    main()  # 启动完整的 NEU 检索评估流程。
