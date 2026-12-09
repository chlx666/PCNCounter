"""
检测结果评估模块

用「修改再训练」人工校正导出的验证集真值（validation_gt.csv），
对检测结果 *_globinfo.csv 计算 Precision / Recall / F1，
并按包囊框面积分桶给出 Recall，便于定位「大包囊漏检」等问题。
"""

import os
from datetime import datetime

import pandas as pd

REQUIRED = ['xmin', 'ymin', 'xmax', 'ymax']


def _iou(a, b):
    """两个框的 IoU（a/b 为带 xmin,ymin,xmax,ymax 的 Series 或 dict）"""
    ix1 = max(a['xmin'], b['xmin'])
    iy1 = max(a['ymin'], b['ymin'])
    ix2 = min(a['xmax'], b['xmax'])
    iy2 = min(a['ymax'], b['ymax'])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a['xmax'] - a['xmin']) * max(0.0, a['ymax'] - a['ymin'])
    area_b = max(0.0, b['xmax'] - b['xmin']) * max(0.0, b['ymax'] - b['ymin'])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _bucket(area):
    if area < 32 * 32:
        return 'small (<32x32)'
    if area < 96 * 96:
        return 'medium (32x32~96x96)'
    return 'large (>96x96)'


def _normalise(df, name_col):
    df = df.copy()
    for col in REQUIRED + ['confidence']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=REQUIRED)
    # 检测结果里 img_id 常是绝对路径，真值里是文件名，统一按文件名匹配
    df['_img'] = df[name_col].astype(str).map(lambda p: os.path.basename(p.replace('\\', '/')))
    return df


def write_validation_gt(rows, path):
    """把验证集真值（绝对坐标）写成 CSV"""
    cols = ['img_name', 'xmin', 'ymin', 'xmax', 'ymax', 'class']
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return path


def evaluate_globinfo(globinfo_csv, gt_csv, iou_thresh=0.5, out_dir=None):
    """
    评估检测结果，返回 (stats_dict, report_path)。

    globinfo_csv: 检测结果 *_globinfo.csv
    gt_csv:       人工校正真值 validation_gt.csv（列 img_name,xmin,ymin,xmax,ymax,class）
    """
    det = _normalise(pd.read_csv(globinfo_csv), 'img_id')
    gt = _normalise(pd.read_csv(gt_csv), 'img_name')

    det_g = dict(list(det.groupby('_img')))
    gt_g = dict(list(gt.groupby('_img')))
    common_imgs = sorted(set(gt_g) & set(det_g))
    missing_imgs = sorted(set(gt_g) - set(det_g))

    tp = fp = fn = 0
    per_image = []
    bucket_total = {}
    bucket_hit = {}

    def _count_gt(grow, hit=False):
        area = (grow['xmax'] - grow['xmin']) * (grow['ymax'] - grow['ymin'])
        b = _bucket(area)
        bucket_total[b] = bucket_total.get(b, 0) + 1
        if hit:
            bucket_hit[b] = bucket_hit.get(b, 0) + 1

    for img in common_imgs:
        d = det_g[img]
        if 'confidence' in d.columns:
            d = d.sort_values('confidence', ascending=False)
        g = gt_g[img]
        used = set()
        img_tp = 0
        for _, row in d.iterrows():
            best_i, best_iou = -1, 0.0
            for gi, grow in g.iterrows():
                if gi in used:
                    continue
                v = _iou(row, grow)
                if v > best_iou:
                    best_iou, best_i = v, gi
            if best_iou >= iou_thresh:
                tp += 1
                img_tp += 1
                used.add(best_i)
                _count_gt(g.loc[best_i], hit=True)
            else:
                fp += 1
        img_fn = len(g) - len(used)
        fn += img_fn
        for gi, grow in g.iterrows():
            if gi not in used:
                _count_gt(grow)
        per_image.append((img, img_tp, len(d) - img_tp, img_fn))

    # 完全没有检测结果的验证图片，其真值全部计为漏检
    for img in missing_imgs:
        g = gt_g[img]
        fn += len(g)
        for _, grow in g.iterrows():
            _count_gt(grow)
        per_image.append((img, 0, 0, len(g)))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    buckets = {}
    for b, total in sorted(bucket_total.items()):
        hit = bucket_hit.get(b, 0)
        buckets[b] = {'gt': total, 'tp': hit, 'recall': hit / total if total else 0.0}

    stats = {
        'tp': tp, 'fp': fp, 'fn': fn,
        'precision': precision, 'recall': recall, 'f1': f1,
        'images': len(common_imgs) + len(missing_imgs),
        'missing_images': missing_imgs,
        'buckets': buckets,
        'iou_thresh': iou_thresh,
    }

    out_dir = out_dir or os.path.dirname(os.path.abspath(globinfo_csv))
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, 'evaluation_report.txt')

    lines = [
        '=' * 62,
        ' PCNCounter 验证集评估报告',
        '=' * 62,
        f'生成时间:     {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        f'检测结果:     {globinfo_csv}',
        f'验证集真值:   {gt_csv}',
        f'匹配 IoU 阈值: {iou_thresh}',
        f'参与评估图片: {len(common_imgs) + len(missing_imgs)} 张'
        f'（其中 {len(missing_imgs)} 张无任何检测结果）',
        '',
        '【总体指标】',
        f'  TP = {tp}   FP = {fp}   FN = {fn}',
        f'  Precision = {precision * 100:.2f}%',
        f'  Recall    = {recall * 100:.2f}%   <- 漏检主要看这一项',
        f'  F1        = {f1 * 100:.2f}%',
        '',
        '【按包囊尺寸分桶的 Recall】',
    ]
    for b, v in buckets.items():
        lines.append(f'  {b:<24} {v["tp"]}/{v["gt"]} = {v["recall"] * 100:.2f}%')
    lines += ['', '【逐张图片 (TP / FP / FN)】']
    for img, itp, ifp, ifn in per_image:
        lines.append(f'  {img}: {itp} / {ifp} / {ifn}')
    lines += ['', '=' * 62, '']

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    return stats, report_path
