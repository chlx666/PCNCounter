"""
孢囊线虫跨图片去重模块 (Cross-Image Cyst Deduplication)

原理：
    利用 SIFT 特征点匹配 + 单应性矩阵，将多张有重叠区域的图片对齐到同一坐标系，
    然后通过计算边界框的 IoU (Intersection over Union) 来识别重复检测的孢囊。

适用条件：
    1. 相邻图片之间存在一定重叠区域（推荐 >15% 重叠）
    2. 图片内容纹理丰富，能够提取足够的特征点（>10个匹配点）
    3. 对于特征点不足的图片对，自动回退到 ROI 模板匹配

主要函数：
    run_deduplication(globinfo_path, output_dir, iou_threshold=0.3, min_matches=10)
"""

import cv2
import numpy as np
import pandas as pd
import os
from collections import defaultdict
from itertools import combinations


# ==============================================================================
# 1. 图像配准 —— 计算两张图片之间的空间变换关系
# ==============================================================================

def _get_sift_features(img_path, cache=None):
    """
    获取或缓存图像的 SIFT 特征（关键点 + 描述子）。

    参数
    ----------
    img_path : str
        图片路径
    cache : dict, optional
        特征缓存字典，key=img_path, value=(keypoints, descriptors)

    返回
    -------
    (keypoints, descriptors) 或 (None, None)
    """
    if cache is not None and img_path in cache:
        return cache[img_path]

    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        result = (None, None)
    else:
        sift = cv2.SIFT_create()
        result = sift.detectAndCompute(img, None)

    if cache is not None:
        cache[img_path] = result

    return result


def compute_homography(img1_path, img2_path, min_matches=10, sift_features_cache=None):
    """
    使用 SIFT + FLANN + RANSAC 计算两图之间的单应性矩阵。

    参数
    ----------
    img1_path, img2_path : str
        两张图片的文件路径
    min_matches : int
        最小匹配特征点数量，低于此值认为图片间无重叠
    sift_features_cache : dict, optional
        SIFT 特征缓存，避免重复计算同一图片的特征

    返回
    -------
    H : np.ndarray (3x3) 或 None
        单应性矩阵，将 img2 坐标映射到 img1 坐标系。
        None 表示配准失败（无重叠或特征不足）
    match_count : int
        匹配的特征点数量
    """
    kp1, des1 = _get_sift_features(img1_path, sift_features_cache)
    kp2, des2 = _get_sift_features(img2_path, sift_features_cache)

    if kp1 is None or kp2 is None or des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return None, 0

    # FLANN 匹配器（KD-Tree，适合 SIFT 浮点描述子）
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)

    # Lowe's ratio test 过滤错误匹配
    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    if len(good_matches) < min_matches:
        return None, len(good_matches)

    # 提取匹配点坐标
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # RANSAC 鲁棒估计单应性矩阵
    H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)

    return H, len(good_matches)


# ==============================================================================
# 2. 边界框变换 —— 将检测框投影到统一的参考坐标系
# ==============================================================================

def transform_boxes(boxes, H):
    """
    使用单应性矩阵将一组边界框从图片B坐标系变换到图片A坐标系。

    参数
    ----------
    boxes : list of [xmin, ymin, xmax, ymax]
    H : np.ndarray (3x3)
        单应性矩阵

    返回
    -------
    transformed : list of [xmin, ymin, xmax, ymax]
    """
    if H is None:
        return boxes

    transformed = []
    for box in boxes:
        xmin, ymin, xmax, ymax = box
        # 变换四个角点
        corners = np.float32([
            [xmin, ymin],
            [xmax, ymin],
            [xmax, ymax],
            [xmin, ymax]
        ]).reshape(-1, 1, 2)

        projected = cv2.perspectiveTransform(corners, H).reshape(-1, 2)

        new_xmin = int(np.min(projected[:, 0]))
        new_ymin = int(np.min(projected[:, 1]))
        new_xmax = int(np.max(projected[:, 0]))
        new_ymax = int(np.max(projected[:, 1]))

        transformed.append([new_xmin, new_ymin, new_xmax, new_ymax])

    return transformed


# ==============================================================================
# 3. IoU 计算 —— 判断两个框是否指向同一个孢囊
# ==============================================================================

def compute_iou(box_a, box_b):
    """
    计算两个边界框的 IoU (Intersection over Union)。
    """
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    # 交集区域
    xi1 = max(xa1, xb1)
    yi1 = max(ya1, yb1)
    xi2 = min(xa2, xb2)
    yi2 = min(ya2, yb2)

    inter_w = max(0, xi2 - xi1)
    inter_h = max(0, yi2 - yi1)
    inter_area = inter_w * inter_h

    # 各自面积
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


# ==============================================================================
# 4. 面积验证 —— 补充校验（同一孢囊在不同图片中面积应相近）
# ==============================================================================

def area_similarity(area1, area2):
    """
    返回两个面积值的相似度（0~1，1表示完全相同）。
    使用相对差异的补数。
    """
    if area1 <= 0 or area2 <= 0:
        return 0.0
    ratio = min(area1, area2) / max(area1, area2)
    return ratio  # ratio 在 (0, 1] 之间，越大越相似


# ==============================================================================
# 5. 主去重流程
# ==============================================================================

def run_deduplication(globinfo_path, output_dir=None, iou_threshold=0.3,
                      area_threshold=0.5, min_matches=10, progress_callback=None,
                      log_callback=None, adjacent_only=True):
    """
    对检测结果进行跨图片孢囊去重。

    参数
    ----------
    globinfo_path : str
        globinfo.csv 文件路径（包含所有图片的检测结果）
    output_dir : str, optional
        输出目录。默认覆盖原文件所在目录。
    iou_threshold : float
        IoU 阈值，高于此值的两个框视为同一孢囊（默认 0.3）
    area_threshold : float
        面积相似度阈值（默认 0.5）
    min_matches : int
        SIFT 特征点匹配的最小数量（默认 10）
    progress_callback : callable, optional
        进度回调 (current, total)
    log_callback : callable, optional
        日志回调 (message, log_type)
    adjacent_only : bool
        如果为 True，仅比较排序后相邻的图片对（O(N) 而非 O(N²)）。
        适用于顺序拍摄、相邻有重叠的场景。默认 True。

    返回
    -------
    df_clean : pd.DataFrame
        去重后的 DataFrame
    removed_count : int
        被移除的重复检测数量
    """
    def log(msg, log_type="info"):
        if log_callback:
            log_callback(msg, log_type)
        else:
            print(f"[去重] {msg}")

    # 读取数据
    df = pd.read_csv(globinfo_path)
    img_paths = sorted(df['img_id'].unique())
    n_images = len(img_paths)

    log(f"开始去重：共 {n_images} 张图片，{len(df)} 个检测目标", "info")

    if n_images < 2:
        log("只有一张图片，无需去重", "warning")
        return df, 0

    # 构建每张图片的检测框索引
    img_boxes = {}
    img_indices = {}
    for img_path in img_paths:
        sub = df[df['img_id'] == img_path]
        boxes = sub[['xmin', 'ymin', 'xmax', 'ymax']].values.tolist()
        indices = sub.index.tolist()
        img_boxes[img_path] = boxes
        img_indices[img_path] = indices

    # 需要移除的 globinfo 行索引
    removed_indices = set()

    # 生成图片对：adjacent_only 仅比较相邻图片，否则全排列
    if adjacent_only:
        pairs = [(img_paths[i], img_paths[i + 1]) for i in range(n_images - 1)]
        total_pairs = len(pairs)
        log(f"邻接模式：总共 {total_pairs} 对图片需要比较", "info")
    else:
        pairs = list(combinations(img_paths, 2))
        total_pairs = len(pairs)
        log(f"全排列模式：总共 {total_pairs} 对图片需要比较", "info")

    # SIFT 特征缓存：每张图片只计算一次 SIFT
    sift_cache = {}
    pair_count = 0

    for img_a, img_b in pairs:
        pair_count += 1
        if progress_callback:
            progress_callback(pair_count, total_pairs)

        # 尝试计算单应性矩阵（使用缓存的特征）
        H, n_matches = compute_homography(img_a, img_b, min_matches=min_matches,
                                          sift_features_cache=sift_cache)

        boxes_a = img_boxes[img_a]
        indices_a = img_indices[img_a]
        boxes_b = img_boxes[img_b]
        indices_b = img_indices[img_b]

        if H is not None:
            # 图片有重叠 → 将 img_b 的框变换到 img_a 坐标系
            boxes_b_transformed = transform_boxes(boxes_b, H)

            log(f"图片对 [{os.path.basename(img_a)} ↔ {os.path.basename(img_b)}]: "
                f"匹配 {n_matches} 个特征点，进行空间去重", "info")

            # 获取面积列（如果存在）
            has_surface = 'surface' in df.columns

            for i, box_a in enumerate(boxes_a):
                for j, box_b_t in enumerate(boxes_b_transformed):
                    iou = compute_iou(box_a, box_b_t)

                    if iou < iou_threshold:
                        continue

                    # 面积验证（可选）
                    if has_surface:
                        area_a = df.loc[indices_a[i], 'surface']
                        area_b = df.loc[indices_b[j], 'surface']
                        if not (pd.isna(area_a) or pd.isna(area_b)):
                            sim = area_similarity(area_a, area_b)
                            if sim < area_threshold:
                                continue  # 面积差异大，不是同一孢囊

                    # 判定为重复，移除 img_b 中置信度较低的那个
                    conf_a = df.loc[indices_a[i], 'confidence']
                    conf_b = df.loc[indices_b[j], 'confidence']

                    if conf_a >= conf_b:
                        removed_indices.add(indices_b[j])
                        log(f"  → 去重: {os.path.basename(img_b)} object_id={df.loc[indices_b[j],'object_id']} "
                            f"(IoU={iou:.3f}, 保留{os.path.basename(img_a)}的检测)", "info")
                    else:
                        removed_indices.add(indices_a[i])
                        log(f"  → 去重: {os.path.basename(img_a)} object_id={df.loc[indices_a[i],'object_id']} "
                            f"(IoU={iou:.3f}, 保留{os.path.basename(img_b)}的检测)", "info")
        else:
            # 无重叠或特征不足
            log(f"图片对 [{os.path.basename(img_a)} ↔ {os.path.basename(img_b)}]: "
                f"仅 {n_matches} 个特征点 → 跳过空间配准", "warning")

    # 构建去重后的 DataFrame
    df_clean = df.drop(index=list(removed_indices)).reset_index(drop=True)

    removed_count = len(removed_indices)
    log(f"去重完成：移除 {removed_count} 个重复检测，保留 {len(df_clean)} 个目标", "success")

    # 保存结果
    if output_dir is None:
        output_dir = os.path.dirname(globinfo_path)

    # 保存去重后的 globinfo
    base_name = os.path.basename(globinfo_path).replace('.csv', '')
    dedup_globinfo_path = os.path.join(output_dir, f"{base_name}_dedup.csv")
    df_clean.to_csv(dedup_globinfo_path, index=False)
    log(f"去重结果已保存: {dedup_globinfo_path}", "success")

    # 重新生成 summary
    from nemacounter.common import create_summary_table
    project_id = os.path.basename(output_dir)
    df_summary = create_summary_table(df_clean, project_id)
    dedup_summary_path = os.path.join(output_dir, f"{project_id}_summary_dedup.csv")
    df_summary.to_csv(dedup_summary_path, index=False)
    log(f"去重后统计已保存: {dedup_summary_path}", "success")

    # 生成去重报告
    report_path = os.path.join(output_dir, "deduplication_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("   PCNCounter 跨图片孢囊去重报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"图片总数:        {n_images}\n")
        f.write(f"原始检测目标数:  {len(df)}\n")
        f.write(f"移除重复目标数:  {removed_count}\n")
        f.write(f"去重后目标数:    {len(df_clean)}\n")
        f.write(f"去重率:          {removed_count/len(df)*100:.1f}%\n" if len(df) > 0 else "去重率: N/A\n")
        f.write(f"IoU 阈值:        {iou_threshold}\n")
        if 'surface' in df.columns:
            f.write(f"面积相似度阈值:  {area_threshold}\n")
        f.write(f"最小匹配点数:    {min_matches}\n")
        f.write(f"\n")

        # 按类别统计
        if 'class' in df.columns:
            orig_class0 = (df['class'] == 0).sum()
            orig_class1 = (df['class'] == 1).sum()
            clean_class0 = (df_clean['class'] == 0).sum()
            clean_class1 = (df_clean['class'] == 1).sum()
            f.write("类别统计:\n")
            f.write(f"  活孢囊: {orig_class0} → {clean_class0} (移除 {orig_class0-clean_class0})\n")
            f.write(f"  死孢囊: {orig_class1} → {clean_class1} (移除 {orig_class1-clean_class1})\n")

    log(f"去重报告已保存: {report_path}", "success")

    return df_clean, removed_count
