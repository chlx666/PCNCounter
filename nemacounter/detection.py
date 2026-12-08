import yolov5
import torch
import os
import cv2
import numpy as np
import pandas as pd
import nemacounter.utils as utils
import nemacounter.common as common
import sys

def get_base_path():
    """获取基础路径，兼容开发环境和打包后的exe"""
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 修复 PyInstaller 打包后 yolov5 的 __file__ 问题
import yolov5.utils.general as yolo_general
if getattr(sys, 'frozen', False):
    yolo_utils_path = os.path.join(get_base_path(), '_internal', 'yolov5', 'utils')
    yolo_general.__file__ = os.path.join(yolo_utils_path, 'general.py')

def _compute_iou(box_a, box_b):
    """计算两个边界框的 IoU (Intersection over Union)"""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _is_contained(inner, outer):
    """判断 inner 框是否完全被 outer 框包含（小框套在大框内）"""
    ix1, iy1, ix2, iy2 = inner
    ox1, oy1, ox2, oy2 = outer
    return ix1 >= ox1 and iy1 >= oy1 and ix2 <= ox2 and iy2 <= oy2


def _containment_ratio(a, b):
    """
    较小框有多少比例的面积落在较大框内（0~1）。
    IoU 以 union 为分母，嵌套小框的 IoU 会很低；这里以 min(area) 为分母，
    能可靠识别「一个框套在另一个框里」，并容忍切片拼接的 1~3 px 坐标偏差。
    """
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    min_area = min(area_a, area_b)
    return inter / min_area if min_area > 0 else 0.0


def suppress_overlapping_cysts(df, iou_thresh, containment_thresh=0.85):
    """
    跨类别抑制（独立于 YOLO 内部 NMS）：按置信度保留最优框，删除重复框。

    两条判定规则：
      1) IoU >= iou_thresh —— 两个框高度重叠；
      2) 覆盖比例 >= containment_thresh —— 小框几乎完全落在大框内。
         两个独立包囊不可能一个完全套在另一个里面，因此这必然是同一目标
         被不同尺度 / 切片 / TTA 重复检出，应只保留置信度高的那个。
    """
    if len(df) == 0 or 'confidence' not in df.columns:
        return df
    df = df.sort_values('confidence', ascending=False).reset_index(drop=True)
    boxes = df[['xmin', 'ymin', 'xmax', 'ymax']].to_numpy(dtype=float)
    n = len(df)
    keep = []
    suppressed = set()
    for i in range(n):
        if i in suppressed:
            continue
        keep.append(i)
        bi = boxes[i]
        for j in range(i + 1, n):
            if j in suppressed:
                continue
            bj = boxes[j]
            iou = _compute_iou(bi, bj)
            cov = _containment_ratio(bi, bj)
            if iou >= iou_thresh or cov >= containment_thresh:
                suppressed.add(j)
    return df.loc[keep].reset_index(drop=True)


def suppress_bridge_boxes(df, min_cov=0.20, area_ratio=1.30, max_pair_iou=0.15):
    """
    抑制「桥接框」：一个较大的框同时部分覆盖两个彼此分离的小框，
    而这两个小框之间几乎不重叠。

    这是切片 / 多尺度合并时两个相邻包囊被一个框连起来产生的假框。
    典型表现：两个真实包囊各有一个贴合的小框，另有一个大框跨在两者之间。

    min_cov       : 大框覆盖小框的最小比例（按小框面积）
    area_ratio    : 大框面积至少是被覆盖小框的多少倍
    max_pair_iou  : 两个被覆盖小框之间的最大 IoU（越小说明越是两个独立目标）

    Returns: (过滤后的 df, 删除数量)
    """
    if df is None or len(df) < 3:
        return df, 0
    cols = ('xmin', 'ymin', 'xmax', 'ymax')
    if not all(c in df.columns for c in cols):
        return df, 0

    d = df.reset_index(drop=True).copy()
    boxes = d[list(cols)].to_numpy(dtype=float)
    areas = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    drop = set()
    n = len(boxes)

    for i in range(n):
        if areas[i] <= 0:
            continue
        covered = [j for j in range(n)
                   if j != i and areas[j] > 0
                   and areas[j] < areas[i] / area_ratio
                   and _containment_ratio(boxes[i], boxes[j]) >= min_cov]
        if len(covered) < 2:
            continue
        if all(_compute_iou(boxes[a], boxes[b]) < max_pair_iou
               for a in range(len(covered)) for b in range(a + 1, len(covered))):
            drop.add(i)

    if drop:
        d = d.drop(index=sorted(drop)).reset_index(drop=True)
    return d, len(drop)


def filter_boxes_by_size(df, min_size=0, max_size=0):
    """
    按框边长过滤（原图像素坐标），0 = 不限制。
    规则：短边 >= min_size，长边 <= max_size。
    返回 (过滤后的 DataFrame, 被过滤掉的框数)。
    """
    if len(df) == 0 or (min_size <= 0 and max_size <= 0):
        return df, 0
    w = (df['xmax'] - df['xmin']).abs()
    h = (df['ymax'] - df['ymin']).abs()
    short = np.minimum(w, h)
    long = np.maximum(w, h)
    keep = pd.Series(True, index=df.index)
    if min_size > 0:
        keep &= short >= min_size
    if max_size > 0:
        keep &= long <= max_size
    out = df[keep].reset_index(drop=True)
    return out, int((~keep).sum())


def _draw_dashed_rect(img, p1, p2, color, thickness=1, dash=6):
    """虚线矩形：用于低置信候选框，保持全程序只有绿/红两种框色"""
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def _brown_ratio(patch):
    """框内棕褐色像素占比（RGB 输入）"""
    if patch.size == 0:
        return 0.0
    r = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    b = patch[:, :, 2].astype(np.int16)
    brown = (r > g + 5) & (g >= b - 10) & (r < 215) & (g < 170)
    return float(brown.mean())


def shape_prior_score(img_rgb, box):
    """
    包囊的形状/颜色先验打分（0~1）：近似圆形、棕褐色、与白色滤纸有对比。
    仅用于候选框排序和明显杂质过滤，不替代模型判断。
    """
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    bw, bh = x2 - x1, y2 - y1
    aspect = max(bw, bh) / max(1.0, min(bw, bh))
    aspect_score = max(0.0, 1.0 - (aspect - 1.0) / 1.5)
    patch = img_rgb[y1:y2, x1:x2]
    brown_score = min(1.0, _brown_ratio(patch) / 0.6)
    contrast_score = max(0.0, 1.0 - float(patch.mean()) / 255.0)
    return round(0.45 * aspect_score + 0.35 * brown_score + 0.20 * contrast_score, 4)


def apply_shape_prior(df, img_rgb, enabled=False, max_aspect_ratio=2.5,
                      min_candidate_score=0.25):
    """
    形状先验后处理：
      - 给每个框加 prior_score 列
      - enabled 时删除长宽比 > max_aspect_ratio 的细长框（根须/碎屑）
      - 候选框按 prior_score 过滤，减少虚线干扰
    """
    df = df.copy()
    if len(df) == 0:
        df['prior_score'] = pd.Series(dtype=float)
        return df
    df['prior_score'] = [shape_prior_score(img_rgb, b)
                         for b in df[['xmin', 'ymin', 'xmax', 'ymax']].to_numpy()]
    if enabled:
        bw = (df['xmax'] - df['xmin']).abs()
        bh = (df['ymax'] - df['ymin']).abs()
        ratio = np.maximum(bw, bh) / np.maximum(1.0, np.minimum(bw, bh))
        df = df[ratio <= max_aspect_ratio]
    if 'candidate' in df.columns:
        df = df[(~df['candidate'].astype(bool)) | (df['prior_score'] >= min_candidate_score)]
    return df.reset_index(drop=True)


class PCNCounterDetection:

    def __init__(self, weights_path, conf_thesh=0.5, iou_thresh=0.3, device='cpu',
                 log_callback=None, suppress_iou=None, candidate_conf=0.15,
                 slice_enabled=False, slice_size=640, slice_overlap=0.2,
                 multi_scale=False, tta=False, shape_prior=False,
                 min_box_size=20, max_box_size=0):
        self.min_box_size = max(0, int(min_box_size))
        self.max_box_size = max(0, int(max_box_size))
        self.device = device
        self.log_callback = log_callback
        self.custom_model = yolov5.load(weights_path)

        # 模型内部：置信度门槛 + YOLO NMS（iou_thresh）
        self.custom_model.conf = conf_thesh
        self.custom_model.iou = iou_thresh
        self.conf_thresh = float(conf_thesh)
        self.iou_thresh = float(iou_thresh)
        # 独立的跨类别抑制阈值，与上面的 NMS 分开
        self.suppress_iou = (float(suppress_iou) if suppress_iou is not None
                             else min(1.0, self.iou_thresh + 0.2))
        # 一次推理拿到低置信框，再按 conf_thresh 分流为正式/候选
        self.candidate_conf = min(float(candidate_conf), self.conf_thresh)

        self.slice_enabled = bool(slice_enabled)
        self.slice_size = max(256, int(slice_size))
        self.slice_overlap = min(0.5, max(0.0, float(slice_overlap)))
        self.multi_scale = bool(multi_scale)
        self.tta = bool(tta)
        self.shape_prior = bool(shape_prior)

        # input_size 必须与训练 --imgsz 保持一致
        self.input_size = 1920

    def _log(self, msg, log_type="info"):
        if self.log_callback:
            self.log_callback(msg, log_type)
        else:
            print(f"[DEBUG] {msg}")

    def _infer_once(self, img_rgb, infer_size, conf, flip=False):
        """单次推理，返回原图坐标系的框；flip 时自动还原水平翻转"""
        src = cv2.flip(img_rgb, 1) if flip else img_rgb
        saved_conf = self.custom_model.conf
        self.custom_model.conf = conf
        try:
            results = self.custom_model(src, infer_size)
            df = results.pandas().xyxy[0].copy()
        finally:
            self.custom_model.conf = saved_conf
        if len(df) == 0:
            return df
        if flip:
            w = img_rgb.shape[1]
            x1 = w - df['xmax'].to_numpy()
            x2 = w - df['xmin'].to_numpy()
            df['xmin'], df['xmax'] = x1, x2
        return df

    def _slice_starts(self, length, size, overlap):
        step = max(1, int(size * (1.0 - overlap)))
        starts = list(range(0, max(1, length - size + 1), step))
        last = max(0, length - size)
        if last not in starts:
            starts.append(last)
        return sorted({s for s in starts if s < length})

    def _detect_at_scales(self, img_rgb, scales, conf):
        frames = []
        for size in scales:
            frames.append(self._infer_once(img_rgb, size, conf))
            if self.tta:
                frames.append(self._infer_once(img_rgb, size, conf, flip=True))
        return frames

    def detect_objects(self, img):
        """
        返回检测表，额外包含：
          candidate   : 置信度低于正式阈值、只用于人工复核的候选框
          prior_score : 形状/颜色先验得分
        """
        conf = self.candidate_conf
        frames = []

        # 1) 整图推理（可选多尺度 / 翻转 TTA）
        scales = ([int(self.input_size * s) for s in (0.75, 1.0, 1.25)]
                  if self.multi_scale else [self.input_size])
        frames.extend(self._detect_at_scales(img, scales, conf))

        # 2) 切片推理：整图 + 重叠切片，提升小目标/密集目标召回
        if self.slice_enabled:
            h, w = img.shape[:2]
            size = self.slice_size
            xs = self._slice_starts(w, size, self.slice_overlap)
            ys = self._slice_starts(h, size, self.slice_overlap)
            tile_size = max(640, int(size * 1.5))
            for y in ys:
                for x in xs:
                    tile = img[y:min(y + size, h), x:min(x + size, w)]
                    df = self._infer_once(tile, tile_size, conf)
                    if len(df) == 0:
                        continue
                    df['xmin'] += x
                    df['xmax'] += x
                    df['ymin'] += y
                    df['ymax'] += y
                    frames.append(df)

        frames = [f for f in frames if f is not None and len(f) > 0]
        if not frames:
            return pd.DataFrame(columns=['xmin', 'ymin', 'xmax', 'ymax', 'confidence',
                                         'class', 'name', 'class_name', 'candidate', 'prior_score'])

        df = pd.concat(frames, ignore_index=True)
        # 统一做一次跨类别抑制（阈值独立于 YOLO NMS）
        df = suppress_overlapping_cysts(df, self.suppress_iou)
        # 抑制跨在两个包囊之间的桥接假框（切片/多尺度合并产物）
        df, n_bridge = suppress_bridge_boxes(df)
        # 按边长剔除过小/过大的误检框（正式框与候选框一并过滤）
        df, n_size_filtered = filter_boxes_by_size(
            df, self.min_box_size, self.max_box_size)

        if 'class' in df.columns:
            df['class'] = df['class'].astype(int)
        class_names = {0: '活孢囊', 1: '死孢囊'}
        df['class_name'] = (df['class'].map(class_names).fillna(df['class'].astype(str))
                            if 'class' in df.columns else '死孢囊')
        df['candidate'] = df['confidence'] < self.conf_thresh
        df[['xmin', 'ymin', 'xmax', 'ymax']] = df[['xmin', 'ymin', 'xmax', 'ymax']].round().astype(int)

        # 形状/颜色先验打分与可选过滤
        df = apply_shape_prior(df, img, enabled=self.shape_prior)

        main = df[~df['candidate']]
        cand_n = int(df['candidate'].sum())
        live = int((main['class'] == 0).sum()) if 'class' in main.columns else 0
        dead = int((main['class'] == 1).sum()) if 'class' in main.columns else 0
        self._log(f"检测到 {len(main)} 个目标: 活孢囊={live}, 死孢囊={dead}；"
                  f"另有 {cand_n} 个低置信候选框（虚线显示，不计入统计）")
        if n_bridge:
            self._log(f"过滤 {n_bridge} 个跨框假目标（同时压在两个包囊上的大框）", "info")
        if n_size_filtered:
            self._log(f"按边长过滤 {n_size_filtered} 个框"
                      f"（最小 {self.min_box_size or '不限'} / 最大 {self.max_box_size or '不限'} px）", "info")
        return df
    


def add_boxes_on_image(boxes, img, classes=None, candidates=None):
    """
    在 RGB 图像上绘制检测框（绿=活孢囊，红=死孢囊）。
    candidates: 与 boxes 等长的布尔列表，True 用细虚线 + '?' 标注低置信候选框，
                颜色仍按类别使用绿/红，不引入第三种颜色。
    """
    colors = {0: (0, 255, 0), 1: (255, 0, 0)}

    for i, box in enumerate(boxes):
        xmin, ymin, xmax, ymax = [int(v) for v in box[:4]]
        cls_id = 1
        if classes is not None and i < len(classes):
            try:
                cls_id = int(classes[i])
            except (TypeError, ValueError):
                cls_id = 1
        color = colors.get(cls_id, (255, 0, 0))
        is_cand = bool(candidates[i]) if candidates is not None and i < len(candidates) else False
        if is_cand:
            _draw_dashed_rect(img, (xmin, ymin), (xmax, ymax), color, thickness=1, dash=6)
            cv2.putText(img, "?", (xmin, max(12, ymin - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, 2)        
    
def create_project_dirs_structure(dpath_outdir, project_id, display_boxes=False):
    dpath_project = os.path.join(dpath_outdir, project_id)
    os.makedirs(dpath_project, mode=0o755, exist_ok=True)
    if display_boxes:
        os.makedirs(os.path.join(dpath_project, 'img', 'bounding_boxes'),
                    mode=0o755, exist_ok=True)
            
            
def _run_detection_on_images(lst_img_paths, detection_model, output_dir, project_id,
                             add_boxes_overlay, progress_callback, log_callback,
                             show_candidates=True):
    """对一组图片运行检测，返回 (lst_df, total_images, live, dead, lst_candidates)"""
    def log(msg, log_type="info"):
        if log_callback:
            log_callback(msg, log_type)

    lst_df = []
    lst_cand = []
    total_images = len(lst_img_paths)
    live_count = 0
    dead_count = 0

    for idx, img_path in enumerate(lst_img_paths):
        log(f"处理图片 ({idx+1}/{total_images}): {os.path.basename(img_path)}", "info")
        try:
            img = common.read_image(img_path)
            df_all = detection_model.detect_objects(img)
            if 'candidate' in df_all.columns:
                df_main = df_all[~df_all['candidate']].copy()
                df_cand = df_all[df_all['candidate']].copy()
            else:
                df_main = df_all.copy()
                df_cand = df_all.iloc[0:0].copy()

            df_main['img_id'] = img_path
            df_main['object_id'] = range(1, len(df_main) + 1)
            if 'class' in df_main.columns:
                live_count += (df_main['class'] == 0).sum()
                dead_count += (df_main['class'] == 1).sum()

            if len(df_cand) > 0:
                df_cand['img_id'] = img_path
                lst_cand.append(df_cand)

            if add_boxes_overlay:
                boxes = common.create_boxes(df_main)
                classes = df_main['class'].tolist() if 'class' in df_main.columns else None
                add_boxes_on_image(boxes, img, classes=classes)
                if show_candidates and len(df_cand) > 0:
                    cboxes = common.create_boxes(df_cand)
                    cclasses = df_cand['class'].tolist() if 'class' in df_cand.columns else None
                    add_boxes_on_image(cboxes, img, classes=cclasses,
                                       candidates=[True] * len(cboxes))
                fpath_out_img = os.path.join(output_dir, project_id,
                                             'img/bounding_boxes',
                                             f"{project_id}_{os.path.basename(img_path)}")
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                if not common.imwrite_unicode(fpath_out_img, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80]):
                    log(f"保存图片失败: {fpath_out_img}", "error")
            lst_df.append(df_main)
        except Exception as e:
            log(f"处理图片出错: {os.path.basename(img_path)}, 错误: {str(e)}", "error")
            continue

        if progress_callback:
            progress_callback(idx + 1, total_images)

    if lst_cand:
        try:
            df_cand_all = pd.concat(lst_cand, ignore_index=True)
            cand_path = os.path.join(output_dir, project_id, f"{project_id}_candidates.csv")
            df_cand_all.to_csv(cand_path, index=False)
            log(f"低置信候选框已保存: {cand_path}（共 {len(df_cand_all)} 个，未计入统计）", "info")
        except Exception as e:
            log(f"保存候选框失败: {str(e)}", "warning")

    return lst_df, total_images, int(live_count), int(dead_count), lst_cand


def _statistics_detection(dct_args, detection_model, add_boxes_overlay, base_path,
                          progress_callback, log_callback):
    """统计模式：按一级子目录分别检测，返回子目录统计信息"""
    def log(msg, log_type="info"):
        if log_callback:
            log_callback(msg, log_type)

    input_dir = dct_args['input_directory']
    output_dir = dct_args['output_directory']
    project_id = dct_args['project_id']

    # 获取一级子目录
    try:
        subdirs = sorted([
            d for d in os.listdir(input_dir)
            if os.path.isdir(os.path.join(input_dir, d))
        ])
    except Exception as e:
        log(f"读取输入目录失败: {str(e)}", "error")
        return False

    if not subdirs:
        log("输入目录下没有找到任何子文件夹！", "warning")
        return False

    log(f"统计模式：发现 {len(subdirs)} 个一级子目录", "info")

    # 创建主项目输出目录
    dpath_project = os.path.join(output_dir, project_id)
    if not os.path.isdir(dpath_project):
        os.makedirs(dpath_project, mode=0o755)

    subdir_stats = []
    total_processed = 0

    for s_idx, subdir_name in enumerate(subdirs):
        subdir_path = os.path.join(input_dir, subdir_name)
        log(f"\n{'='*50}", "info")
        log(f"[{s_idx+1}/{len(subdirs)}] 正在处理子目录: {subdir_name}", "info")

        # 列举该子目录下的图片
        lst_imgs = utils.list_image_files(subdir_path)
        if not lst_imgs:
            log(f"  子目录 '{subdir_name}' 中未找到图片，跳过", "warning")
            subdir_stats.append({
                'name': subdir_name,
                'live': 0, 'dead': 0,
                'total_images': 0,
                'globinfo_path': '',
                'sub_output_dir': ''
            })
            continue

        log(f"  找到 {len(lst_imgs)} 张图片", "info")

        # 子项目ID = 主项目ID_子目录名
        sub_project_id = f"{project_id}_{subdir_name}"

        # 创建子目录输出结构
        sub_output = os.path.join(dpath_project, subdir_name)
        os.makedirs(sub_output, mode=0o755)
        if add_boxes_overlay:
            os.makedirs(os.path.join(sub_output, sub_project_id, 'img', 'bounding_boxes'), mode=0o755)

        # 运行检测
        lst_df, total_imgs, live, dead, _ = _run_detection_on_images(
            lst_imgs, detection_model, sub_output, sub_project_id,
            add_boxes_overlay, progress_callback, log_callback,
            show_candidates=dct_args.get('show_candidates', 1)
        )

        # 保存子 globinfo 和 summary
        if lst_df:
            df_global = common.create_global_table(lst_df, sub_project_id)
            globinfo_path = os.path.join(sub_output, f"{sub_project_id}_globinfo.csv")
            df_global.to_csv(globinfo_path, index=False)

            df_summary = common.create_summary_table(df_global, sub_project_id)
            df_summary.to_csv(os.path.join(sub_output, f"{sub_project_id}_summary.csv"), index=False)

            log(f"  子目录 '{subdir_name}' 检测完成: 活孢囊={live}, 死孢囊={dead}", "success")
        else:
            globinfo_path = ''
            log(f"  子目录 '{subdir_name}' 未检测到任何目标", "warning")

        subdir_stats.append({
            'name': subdir_name,
            'live': live,
            'dead': dead,
            'total_images': total_imgs,
            'globinfo_path': globinfo_path,
            'sub_output_dir': sub_output,
            'sub_project_id': sub_project_id
        })
        total_processed += 1

    log(f"\n统计模式检测完成: 共处理 {total_processed}/{len(subdirs)} 个子目录", "success")

    # 返回统计数据，供 GUI 层进行去重和最终统计表生成
    return {
        'work_mode': 'statistics',
        'project_dir': dpath_project,
        'project_id': project_id,
        'subdirs': subdir_stats
    }


def detection_workflow(dct_args, gui=True, progress_callback=None, log_callback=None):
    """
    检测工作流程
    progress_callback: 进度回调函数，接收 (current, total) 两个参数
    log_callback: 日志回调函数，接收 (message, log_type) 两个参数，log_type可为 "info"/"success"/"warning"/"error"
    """
    def log(msg, log_type="info"):
        if log_callback:
            log_callback(msg, log_type)
        else:
            print(f"[LOG] {msg}")
    
    try:
        #   Get the model file path
        base_path = get_base_path()
        config_path = os.path.join(base_path, 'conf', 'config.ini')
        config = common.get_config_info(config_path)
        fpath_model = config['Models']['yolomodel_path']
        
        if not os.path.exists(fpath_model):
            log(f"模型文件不存在: {fpath_model}", "error")
            return False
            
        #   Setup the ressources
        gpu_if_avail = utils.get_bool(dct_args['gpu'])
        add_boxes_overlay = utils.get_bool(dct_args['add_overlay'])
        utils.set_cpu_usage(dct_args['cpu'])
        #   Detect if a GPU is available (and the user wants to use it) to speed up the process
        #device = torch.device('cuda:0' if torch.cuda.is_available() and gpu_if_avail==True else 'cpu')
        device = 'cpu'

        #   初始化检测模型（统计模式和普通模式共用）
        yolo_model_path = dct_args['yolo_model']
        detection_model = PCNCounterDetection(
            yolo_model_path,
            conf_thesh=dct_args['conf_thresh'],
            iou_thresh=dct_args['overlap_thresh'],
            device=device,
            log_callback=log_callback,
            suppress_iou=dct_args.get('suppress_thresh'),
            candidate_conf=dct_args.get('candidate_conf', 0.15),
            slice_enabled=dct_args.get('slice_infer', 0),
            slice_size=dct_args.get('slice_size', 640),
            slice_overlap=dct_args.get('slice_overlap', 0.2),
            multi_scale=dct_args.get('multi_scale', 0),
            tta=dct_args.get('tta', 0),
            shape_prior=dct_args.get('shape_prior', 0),
            min_box_size=dct_args.get('min_box_size', 20),
            max_box_size=dct_args.get('max_box_size', 0),
        )

        # ---- 统计模式分支 ----
        work_mode = dct_args.get('work_mode', 0)
        if work_mode == 1:
            return _statistics_detection(dct_args, detection_model, add_boxes_overlay,
                                         base_path, progress_callback, log_callback)

        # ---- 普通模式 ----
        #   List the input image file paths
        lst_img_paths = utils.list_image_files(dct_args['input_directory'])
        log(f"在输入目录中找到 {len(lst_img_paths)} 张图片", "info")
        
        if len(lst_img_paths) == 0:
            log("未找到任何图片文件！", "warning")
            return False
        
        #   Create the output directory
        create_project_dirs_structure(dct_args['output_directory'], dct_args['project_id'], 
                                            display_boxes=add_boxes_overlay)

        # 运行检测
        lst_df, total_images, live_count, dead_count, _ = _run_detection_on_images(
            lst_img_paths, detection_model,
            dct_args['output_directory'], dct_args['project_id'],
            add_boxes_overlay, progress_callback, log_callback,
            show_candidates=dct_args.get('show_candidates', 1)
        )
            
        ##  Create the global dataframe and save
        dpath_stats = os.path.join(dct_args['output_directory'], dct_args['project_id'])
        df_global = common.create_global_table(lst_df, dct_args['project_id'])
        df_global.to_csv(os.path.join(dpath_stats, 
                                    f"{dct_args['project_id']}_globinfo.csv"), 
                                    index=False)
        
        ##  Create a summary (per image) table.
        df_summary = common.create_summary_table(df_global, dct_args['project_id'])
        df_summary.to_csv(os.path.join(dpath_stats, 
                                    f"{dct_args['project_id']}_summary.csv"),
                                    index=False)
        
        log(f"检测完成！共处理 {len(lst_df)}/{total_images} 张图片", "success")
        return None
        
    except Exception as e:
        log(f"检测过程出错: {str(e)}", "error")
        import traceback
        traceback.print_exc()
        return False
    
    