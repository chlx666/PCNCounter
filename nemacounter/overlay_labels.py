"""
从「画了框的图片」反向生成 YOLO 训练数据集。

框色约定（与检测/再训练模块一致）：
    绿框 (0,255,0) -> class 0 活孢囊
    红框 (0,0,255) -> class 1 死孢囊

功能：
    1. 逐张图片提取绿/红矩形框，生成同名的 .txt 标签（与原图同目录）
    2. 在源目录下建立标准 YOLO 结构：
         images/train, images/val, labels/train, labels/val
    3. 按比例（默认 20% 验证集，固定随机种子）把图片与标签分到 train/val
    4. 生成 dataset.yaml，使该目录可直接用于 YOLOv5 训练
"""

import cv2
import numpy as np
import os
import random
import shutil
from datetime import datetime

import nemacounter.common as common

MIN_LEN = 10       # 组成一条边的最短连续像素数
SIDE_MIN = 0.35    # 候选框四边覆盖率下限（过滤交叉配对产生的假框）

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def _runs_1d(line, min_len):
    """一维布尔数组中所有 >= min_len 的连续段 [(start, end_exclusive)]"""
    out, n, i = [], len(line), 0
    while i < n:
        if not line[i]:
            i += 1
            continue
        j = i
        while j < n and line[j]:
            j += 1
        if j - i >= min_len:
            out.append((i, j))
        i = j
    return out


def _scan_lines(mask):
    """扫描所有水平/垂直颜色线段，并把邻近的重复行/列合并为一条线"""
    binary = mask > 0
    h, w = binary.shape
    raw_h = [(x1, x2, y) for y in range(h) for x1, x2 in _runs_1d(binary[y], MIN_LEN)]
    raw_v = [(y1, y2, x) for x in range(w) for y1, y2 in _runs_1d(binary[:, x], MIN_LEN)]

    def merge(raw):
        raw.sort(key=lambda t: (t[2], t[0], t[1]))
        clusters = []
        for s in raw:
            for cl in clusters:
                a = cl[-1]
                if abs(s[2] - a[2]) <= 3 and abs(s[0] - a[0]) <= 5 and abs(s[1] - a[1]) <= 5:
                    cl.append(s)
                    break
            else:
                clusters.append([s])
        return [(float(np.mean([c[0] for c in cl])),
                 float(np.mean([c[1] for c in cl])),
                 float(np.mean([c[2] for c in cl]))) for cl in clusters]

    return merge(raw_h), merge(raw_v)


def _side_coverage(mask, x1, y1, x2, y2):
    """框四条边附近的颜色像素占比"""
    h, w = mask.shape
    top = float(np.mean(mask[max(0, y1-2):min(h, y1+3), max(0, x1):min(w, x2+1)] > 0))
    bot = float(np.mean(mask[max(0, y2-2):min(h, y2+3), max(0, x1):min(w, x2+1)] > 0))
    left = float(np.mean(mask[max(0, y1):min(h, y2+1), max(0, x1-2):min(w, x1+3)] > 0))
    right = float(np.mean(mask[max(0, y1):min(h, y2+1), max(0, x2-2):min(w, x2+3)] > 0))
    return top, bot, left, right


def extract_boxes_from_image(img_bgr):
    """
    从 BGR 图片中提取框。
    Returns: (green_boxes, red_boxes)，每个框为 (xmin, ymin, xmax, ymax)
    """
    if img_bgr is None:
        return [], []
    b, g, r = cv2.split(img_bgr)
    masks = (
        ((g > 150) & (b < 100) & (r < 100)).astype(np.uint8) * 255,
        ((r > 150) & (g < 100) & (b < 100)).astype(np.uint8) * 255,
    )
    result = []
    for mask in masks:
        hlines, vlines = _scan_lines(mask)
        candidates = set()
        for ax1, ax2, ay in hlines:
            for bx1, bx2, by in hlines:
                if by - ay < MIN_LEN or abs(ax1 - bx1) > 8 or abs(ax2 - bx2) > 8:
                    continue
                x1, x2 = int(round((ax1 + bx1) / 2)), int(round((ax2 + bx2) / 2))
                y1, y2 = int(round(ay)), int(round(by))
                lv = any(abs(vx - x1) <= 8 and vy1 <= y2 + 8 and vy2 >= y1 - 8
                         for vy1, vy2, vx in vlines)
                rv = any(abs(vx - x2) <= 8 and vy1 <= y2 + 8 and vy2 >= y1 - 8
                         for vy1, vy2, vx in vlines)
                if lv and rv:
                    candidates.add((x1, y1, x2, y2))
        good = []
        for box in sorted(candidates, key=lambda t: (t[0], t[1])):
            if min(_side_coverage(mask, *box)) < SIDE_MIN:
                continue
            if any(all(abs(box[i] - o[i]) <= 5 for i in range(4)) for o in good):
                continue
            good.append(box)
        result.append(good)
    return result[0], result[1]


def boxes_to_yolo_lines(green_boxes, red_boxes, width, height):
    """绝对坐标框 -> YOLO 归一化文本行"""
    lines = []
    for cls, boxes in ((0, green_boxes), (1, red_boxes)):
        for x1, y1, x2, y2 in boxes:
            xc = ((x1 + x2) / 2.0) / width
            yc = ((y1 + y2) / 2.0) / height
            bw = (x2 - x1) / float(width)
            bh = (y2 - y1) / float(height)
            lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def _list_top_level_images(folder):
    """只枚举源目录顶层的图片，避免把已生成的 images/ 子目录重复读入"""
    files = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
            files.append(path)
    return files


def _reset_dir(path):
    """清空并重建目录，避免上次运行残留文件混入数据集"""
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def build_dataset_from_folder(folder, val_ratio=0.2, seed=42,
                              progress_callback=None, log_callback=None):
    """
    把包含「画框图片」的文件夹转成可直接训练的 YOLO 数据集。

    Returns: (success, stats, message)
    """
    def log(msg, kind="info"):
        if log_callback:
            log_callback(msg, kind)

    if not os.path.isdir(folder):
        return False, {}, "目录不存在: " + str(folder)

    images = _list_top_level_images(folder)
    if not images:
        return False, {}, "目录中没有找到图片文件"

    stats = {
        'total_images': len(images),
        'ok_images': 0,
        'failed_images': 0,
        'total_boxes': 0,
        'class_0': 0,
        'class_1': 0,
        'train_images': 0,
        'val_images': 0,
        'dataset_dir': folder,
        'started_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    # ---- 1. 逐图生成同名 .txt ----
    pairs = []   # (image_path, label_path)
    for idx, img_path in enumerate(images):
        try:
            if progress_callback:
                progress_callback(idx + 1, len(images))

            img = common.imread_unicode(img_path)
            if img is None:
                stats['failed_images'] += 1
                log(f"无法读取图片，跳过: {os.path.basename(img_path)}", "warning")
                continue

            green, red = extract_boxes_from_image(img)
            h, w = img.shape[:2]
            lines = boxes_to_yolo_lines(green, red, w, h)
            label_path = os.path.splitext(img_path)[0] + ".txt"
            with open(label_path, 'w', encoding='utf-8') as f:
                if lines:
                    f.write('\n'.join(lines) + '\n')

            stats['ok_images'] += 1
            stats['total_boxes'] += len(green) + len(red)
            stats['class_0'] += len(green)
            stats['class_1'] += len(red)
            pairs.append((img_path, label_path))
            log(f"提取完成 ({idx+1}/{len(images)}): {os.path.basename(img_path)} "
                f"— 活{len(green)} 死{len(red)}", "info")
        except Exception as e:
            stats['failed_images'] += 1
            log(f"处理失败 {os.path.basename(img_path)}: {e}", "error")

    if not pairs:
        return False, stats, "没有成功提取出任何标签"

    # ---- 2. 建立标准目录并划分 train/val ----
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        _reset_dir(os.path.join(folder, *sub.split('/')))

    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_ratio)) if len(shuffled) >= 2 else 0
    val_set = shuffled[:n_val]
    train_set = shuffled[n_val:]

    for split, items in (('train', train_set), ('val', val_set)):
        for img_path, label_path in items:
            img_name = os.path.basename(img_path)
            label_name = os.path.basename(label_path)
            shutil.copy2(img_path, os.path.join(folder, 'images', split, img_name))
            shutil.copy2(label_path, os.path.join(folder, 'labels', split, label_name))
    stats['train_images'] = len(train_set)
    stats['val_images'] = len(val_set)

    # ---- 3. dataset.yaml ----
    yaml_path = os.path.join(folder, 'dataset.yaml')
    path_text = os.path.abspath(folder).replace('\\', '/')
    yaml_content = (
        "# YOLOv5 训练数据集配置\n"
        "# 由 PCNCounter「从画框图片生成训练数据集」自动生成\n"
        f"# 生成时间: {stats['started_at']}\n"
        f"path: {path_text}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 2\n"
        "names:\n"
        "  0: live_cyst\n"
        "  1: dead_cyst\n"
    )
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    log(f"数据集构建完成: {stats['ok_images']} 张图片 / "
        f"{stats['total_boxes']} 个框 (活{stats['class_0']}, 死{stats['class_1']})", "success")
    log(f"训练集 {stats['train_images']} 张, 验证集 {stats['val_images']} 张", "success")
    log(f"数据集目录: {folder}", "success")
    return True, stats, ""
