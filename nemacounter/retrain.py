"""
修改再训练模块
功能：
1. 加载检测结果的 globinfo.csv + 原始图片
2. 在 OpenCV 交互窗口中人工校正检测框（增/删/改类别）
3. 将校正结果导出为 YOLOv5 训练格式（images + labels 结构）
"""

import cv2
import pandas as pd
import numpy as np
import os
import json
import shutil
import time
from datetime import datetime

import nemacounter.common as common

# ============================================================
# 全局状态（每个图片标注会话的状态）
# ============================================================
drawing = False
selected_box = -1
new_boxes = []       # 新增的框: [xmin, ymin, xmax, ymax, class_id]
deleted_indices = [] # 被删除的原始框索引
original_boxes = []  # 原始检测框: [xmin, ymin, xmax, ymax, class_id, confidence]
current_boxes = []   # 当前有效框 = original_boxes中未被删除的 + new_boxes
img = None
img_original = None

# 当前正在标注的图片信息
current_img_path = ""
current_img_basename = ""

# 记住用户手动调整后的窗口尺寸，切换图片时保持
_last_window_size = None  # (width, height) or None

# 平移与缩放状态
zoom_scale = 1.0          # 缩放比例，1.0=原始大小
pan_offset_x = 0          # 平移偏移（在缩放后图像坐标系中）
pan_offset_y = 0
is_panning = False        # 是否正在平移拖拽
_pan_start_x = 0          # 平移拖拽起始点（窗口坐标）
_pan_start_y = 0
_current_win_name = ""    # 当前窗口名

# 缩放缓存的缩放后图像，避免每次鼠标移动都 resize 原图
_zoomed_cache = None       # 缓存的缩放后图像
_cached_scale = -1.0       # 缓存对应的缩放比例
_view_buffer = None        # 预分配视图画布
_cached_win_size = (0, 0)  # 视图画布对应的窗口尺寸

# 窗口矩形缓存：避免每次鼠标事件都调用 cv2.getWindowImageRect（系统调用开销大）
_cached_win_rect = None    # (x, y, w, h) 或 None
_last_highlighted = -2     # 上一次高亮的框索引，用于避免无变化时的重复重绘

# 缩放限制
ZOOM_MIN = 0.1
ZOOM_MAX = 5.0
ZOOM_STEP = 1.1           # 每次滚轮缩放倍率


def _invalidate_cache():
    """使缩放缓存失效（切换图片或改变缩放时调用）"""
    global _zoomed_cache, _cached_scale, _view_buffer, _cached_win_size, _cached_win_rect
    _zoomed_cache = None
    _cached_scale = -1.0
    _view_buffer = None
    _cached_win_size = (0, 0)
    _cached_win_rect = None


def _get_win_rect():
    """获取窗口矩形（带缓存，避免频繁系统调用）"""
    global _cached_win_rect
    rect = cv2.getWindowImageRect(_current_win_name)
    _cached_win_rect = rect
    return rect


def _window_to_image(wx, wy, win_rect=None):
    """将窗口像素坐标转换为原始图像坐标
    win_rect: 预获取的窗口矩形 (x, y, w, h)，避免重复调用 getWindowImageRect
    """
    global zoom_scale, pan_offset_x, pan_offset_y, img_original
    if img_original is None or zoom_scale < 0.001:
        return wx, wy
    h, w = img_original.shape[:2]
    zw = max(1, int(w * zoom_scale))
    zh = max(1, int(h * zoom_scale))
    rect = win_rect if win_rect else _get_win_rect()
    if rect is None:
        return wx, wy
    _, _, win_w, win_h = rect
    cx = max(0, (win_w - zw) // 2) if zw < win_w else 0
    cy = max(0, (win_h - zh) // 2) if zh < win_h else 0
    img_x = (wx - cx + pan_offset_x) / zoom_scale
    img_y = (wy - cy + pan_offset_y) / zoom_scale
    return img_x, img_y


def _clamp_pan(win_rect=None):
    """限制平移范围：允许把图像拖到窗口中央（pan 可为负），
    但始终保留一小部分图像可见，避免整张图被拖出视口。
    win_rect: 预获取的窗口矩形，避免重复调用 getWindowImageRect
    """
    global pan_offset_x, pan_offset_y, zoom_scale, img_original
    if img_original is None:
        return
    h, w = img_original.shape[:2]
    zw = max(1, int(w * zoom_scale))
    zh = max(1, int(h * zoom_scale))
    rect = win_rect if win_rect else _get_win_rect()
    if rect is None:
        return
    _, _, win_w, win_h = rect
    keep_x = min(60, max(1, win_w // 4))
    keep_y = min(60, max(1, win_h // 4))
    min_x, max_x = -(win_w - keep_x), zw - keep_x
    min_y, max_y = -(win_h - keep_y), zh - keep_y
    pan_offset_x = min(max(pan_offset_x, min_x), max(max_x, min_x))
    pan_offset_y = min(max(pan_offset_y, min_y), max(max_y, min_y))


def _zoom_at_center(factor, win_rect=None):
    """以窗口中心为锚点缩放
    win_rect: 预获取的窗口矩形
    """
    global zoom_scale, pan_offset_x, pan_offset_y
    old_scale = zoom_scale
    zoom_scale = max(ZOOM_MIN, min(ZOOM_MAX, zoom_scale * factor))
    if img_original is None:
        return
    h, w = img_original.shape[:2]
    rect = win_rect if win_rect else _get_win_rect()
    if rect is None:
        return
    _, _, win_w, win_h = rect
    old_zw = max(1, int(w * old_scale))
    old_zh = max(1, int(h * old_scale))
    old_cx = max(0, (win_w - old_zw) // 2) if old_zw < win_w else 0
    old_cy = max(0, (win_h - old_zh) // 2) if old_zh < win_h else 0
    cx_img = ((win_w / 2.0) - old_cx + pan_offset_x) / old_scale
    cy_img = ((win_h / 2.0) - old_cy + pan_offset_y) / old_scale
    zw = max(1, int(w * zoom_scale))
    zh = max(1, int(h * zoom_scale))
    new_cx = max(0, (win_w - zw) // 2) if zw < win_w else 0
    new_cy = max(0, (win_h - zh) // 2) if zh < win_h else 0
    pan_offset_x = cx_img * zoom_scale - win_w / 2.0 + new_cx
    pan_offset_y = cy_img * zoom_scale - win_h / 2.0 + new_cy
    _clamp_pan(win_rect=win_rect)


def _get_current_boxes():
    """获取当前所有有效框（原始保留 + 新增）"""
    global original_boxes, deleted_indices, new_boxes
    result = []
    for i, box in enumerate(original_boxes):
        if i not in deleted_indices:
            result.append(box)  # [xmin, ymin, xmax, ymax, class_id, confidence]
    for box in new_boxes:
        result.append(box)  # [xmin, ymin, xmax, ymax, class_id]
    return result


def _redraw_image(win_rect=None):
    """重绘图片上的所有框（支持平移和缩放，带缓存优化）
    win_rect: 预获取的窗口矩形 (x, y, w, h)，避免重复系统调用
    """
    global img, img_original, selected_box, zoom_scale, pan_offset_x, pan_offset_y
    global _zoomed_cache, _cached_scale, _view_buffer, _cached_win_size
    if img_original is None:
        return

    h, w = img_original.shape[:2]

    # ---- 获取窗口尺寸（使用预获取值，避免系统调用） ----
    rect = win_rect if win_rect else _get_win_rect()
    if rect is None:
        return
    _, _, win_w, win_h = rect
    win_w, win_h = max(1, win_w), max(1, win_h)

    zw = max(1, int(w * zoom_scale))
    zh = max(1, int(h * zoom_scale))

    # ---- 缩放图像缓存：仅当缩放比例改变时才重新 resize ----
    if abs(zoom_scale - _cached_scale) > 0.0001 or _zoomed_cache is None:
        if abs(zoom_scale - 1.0) < 0.001:
            _zoomed_cache = img_original.copy()
        else:
            _zoomed_cache = cv2.resize(img_original, (zw, zh), interpolation=cv2.INTER_LINEAR)
        _cached_scale = zoom_scale
        _view_buffer = None  # 缓存失效，重新分配
    zoomed = _zoomed_cache

    # 计算居中偏移（当缩放后图像小于窗口时居中显示）
    center_x = max(0, (win_w - zw) // 2) if zw < win_w else 0
    center_y = max(0, (win_h - zh) // 2) if zh < win_h else 0

    # 剪裁平移偏移（使用传入的 rect 避免再次调用 getWindowImageRect）
    _clamp_pan(win_rect=rect)

    # ---- 视图画布缓存：仅当窗口尺寸改变时才重新分配 ----
    if _view_buffer is None or _cached_win_size != (win_w, win_h):
        _view_buffer = np.zeros((win_h, win_w, 3), dtype=np.uint8)
        _cached_win_size = (win_w, win_h)

    # 将缩放后图像的可见部分拷贝到画布。
    # 图像左上角在画布中的位置是 (center_x - pan_x, center_y - pan_y)；
    # 与画布求交后再取对应的源区域，避免负平移被当成数组负索引而黑屏。
    sx = int(pan_offset_x)
    sy = int(pan_offset_y)
    dst_x1, dst_y1 = center_x - sx, center_y - sy
    dst_x2, dst_y2 = dst_x1 + zw, dst_y1 + zh
    vx1, vy1 = max(0, dst_x1), max(0, dst_y1)
    vx2, vy2 = min(win_w, dst_x2), min(win_h, dst_y2)
    _view_buffer.fill(0)  # 快速清空
    if vx2 > vx1 and vy2 > vy1:
        src_x1, src_y1 = vx1 - dst_x1, vy1 - dst_y1
        src_x2 = src_x1 + (vx2 - vx1)
        src_y2 = src_y1 + (vy2 - vy1)
        _view_buffer[vy1:vy2, vx1:vx2] = zoomed[src_y1:src_y2, src_x1:src_x2]

    img = _view_buffer

    # 在画布上绘制标注框（靠绿/红颜色区分类别，不再画 Live/Dead 文字）
    current = _get_current_boxes()
    for i, box in enumerate(current):
        bx1, by1, bx2, by2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        cls_id = int(box[4]) if len(box) >= 5 else 1
        color = (0, 255, 0) if cls_id == 0 else (0, 0, 255)
        thickness = 3 if i == selected_box else 2

        # 原始坐标 → 窗口坐标
        vx1 = int(bx1 * zoom_scale) + center_x - int(pan_offset_x)
        vy1 = int(by1 * zoom_scale) + center_y - int(pan_offset_y)
        vx2 = int(bx2 * zoom_scale) + center_x - int(pan_offset_x)
        vy2 = int(by2 * zoom_scale) + center_y - int(pan_offset_y)

        if vx2 > 0 and vy2 > 0 and vx1 < win_w and vy1 < win_h:
            cv2.rectangle(img, (vx1, vy1), (vx2, vy2), color, thickness)

    _draw_legend()


def _draw_legend():
    """绘制操作提示"""
    global img
    instructions = [
        "Left Drag: Draw box (red)",
        "Right Drag: Pan view",
        "Mouse Wheel / + - : Zoom",
        "0 Key: Green box",
        "1 Key: Red box",
        "R Key: Remove hovering box",
        "S Key: Save & Next",
        "ESC Key: Skip this image",
        "Q Key: Save & Quit (resume next time)",
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1
    color = (255, 255, 255)
    x, y = 10, 30
    for i, line in enumerate(instructions):
        cv2.putText(img, line, (x, y + 18 * i), font, scale, color, 1, cv2.LINE_AA)


def _highlight_box(x, y, win_rect=None):
    """高亮鼠标悬停的框（x,y 为窗口坐标，内部转为原始图像坐标判断）
    win_rect: 预获取的窗口矩形
    """
    global selected_box
    selected_box = -1
    img_x, img_y = _window_to_image(x, y, win_rect=win_rect)
    current = _get_current_boxes()
    for i, box in enumerate(current):
        xmin, ymin, xmax, ymax = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        if xmin <= img_x <= xmax and ymin <= img_y <= ymax:
            selected_box = i
            break


def _edit_box_callback(event, x, y, flags, param):
    """鼠标回调函数：左键绘制框 / 右键平移 / 滚轮缩放
    性能优化：每个事件只调用一次 getWindowImageRect，避免频繁系统调用
    """
    global drawing, new_boxes, selected_box
    global pan_offset_x, pan_offset_y, is_panning, _pan_start_x, _pan_start_y, zoom_scale
    global _cached_win_rect, _last_highlighted

    # 每个鼠标事件开始时获取一次窗口矩形（缓存，后续函数复用）
    _cached_win_rect = cv2.getWindowImageRect(_current_win_name)

    if event == cv2.EVENT_RBUTTONDOWN:
        is_panning = True
        _pan_start_x, _pan_start_y = x, y

    elif event == cv2.EVENT_RBUTTONUP:
        is_panning = False

    elif event == cv2.EVENT_MOUSEMOVE:
        if is_panning:
            # 平移视图（减少计算：不做 clamp，只在释放时 clamp）
            dx = _pan_start_x - x
            dy = _pan_start_y - y
            pan_offset_x += dx
            pan_offset_y += dy
            _pan_start_x, _pan_start_y = x, y
            # 允许拖到窗口中央（负偏移），只限制不能把图像完全拖出视口
            _clamp_pan(win_rect=_cached_win_rect)
            _redraw_image(win_rect=_cached_win_rect)
        elif drawing:
            # 左键拖拽中 → 更新框的终点（转为原始坐标）
            img_x, img_y = _window_to_image(x, y, win_rect=_cached_win_rect)
            new_boxes[-1][2] = int(img_x)
            new_boxes[-1][3] = int(img_y)
            _redraw_image(win_rect=_cached_win_rect)
        else:
            # 鼠标悬停 → 仅当高亮框变化时才重绘
            old_selected = selected_box
            _highlight_box(x, y, win_rect=_cached_win_rect)
            if selected_box != old_selected:
                _redraw_image(win_rect=_cached_win_rect)

    elif event == cv2.EVENT_LBUTTONDOWN:
        # 左键按下 → 开始绘制新框，并立即重绘以显示初始红点
        drawing = True
        img_x, img_y = _window_to_image(x, y, win_rect=_cached_win_rect)
        new_boxes.append([int(img_x), int(img_y), int(img_x), int(img_y), 1])
        _redraw_image(win_rect=_cached_win_rect)  # 关键修复：立即显示红框

    elif event == cv2.EVENT_LBUTTONUP:
        if drawing:
            drawing = False
            img_x, img_y = _window_to_image(x, y, win_rect=_cached_win_rect)
            # 正规化坐标
            x_min = min(new_boxes[-1][0], int(img_x))
            x_max = max(new_boxes[-1][0], int(img_x))
            y_min = min(new_boxes[-1][1], int(img_y))
            y_max = max(new_boxes[-1][1], int(img_y))
            new_boxes[-1] = [x_min, y_min, x_max, y_max, new_boxes[-1][4]]
            _redraw_image(win_rect=_cached_win_rect)

    elif event == cv2.EVENT_MOUSEWHEEL:
        # 滚轮缩放
        if flags > 0:
            _zoom_at_center(ZOOM_STEP, win_rect=_cached_win_rect)
        else:
            _zoom_at_center(1.0 / ZOOM_STEP, win_rect=_cached_win_rect)
        _redraw_image(win_rect=_cached_win_rect)


def _remove_selected_box():
    """删除当前高亮的框"""
    global original_boxes, new_boxes, selected_box, deleted_indices
    if selected_box < 0:
        return
    current = _get_current_boxes()
    if selected_box >= len(current):
        return
    # 确定被选中的框在 original_boxes 还是 new_boxes 中
    orig_count = len(original_boxes) - len(deleted_indices)
    if selected_box < orig_count:
        # 在 original_boxes 中，找对应索引
        idx_in_orig = -1
        cnt = 0
        for i in range(len(original_boxes)):
            if i not in deleted_indices:
                if cnt == selected_box:
                    idx_in_orig = i
                    break
                cnt += 1
        if idx_in_orig >= 0:
            deleted_indices.append(idx_in_orig)
    else:
        # 在 new_boxes 中
        new_idx = selected_box - orig_count
        if new_idx < len(new_boxes):
            new_boxes.pop(new_idx)
    selected_box = -1
    _redraw_image()


def _change_selected_class(new_class):
    """修改当前高亮框的类别"""
    global original_boxes, new_boxes, selected_box, deleted_indices
    if selected_box < 0:
        return
    current = _get_current_boxes()
    if selected_box >= len(current):
        return
    orig_count = len(original_boxes) - len(deleted_indices)
    if selected_box < orig_count:
        # 在 original_boxes 中
        cnt = 0
        for i in range(len(original_boxes)):
            if i not in deleted_indices:
                if cnt == selected_box:
                    original_boxes[i][4] = new_class
                    break
                cnt += 1
    else:
        # 在 new_boxes 中
        new_idx = selected_box - orig_count
        if new_idx < len(new_boxes):
            new_boxes[new_idx][4] = new_class
    _redraw_image()


def annotate_single_image(img_path, box_data, win_name="Retrain Annotation"):
    """
    对单张图片进行交互式标注
    img_path: 图片绝对路径
    box_data: 原始检测框列表，每个元素 [xmin, ymin, xmax, ymax, class_id, confidence]

    Returns:
        dict with keys: 'boxes' (final boxes), 'skipped' (bool),
        'finished' (bool), 'img_path' (str)
        每个 box: [xmin, ymin, xmax, ymax, class_id]
    """
    global img, img_original, original_boxes, new_boxes, deleted_indices
    global selected_box, drawing, current_img_path, current_img_basename
    global _last_window_size
    global zoom_scale, pan_offset_x, pan_offset_y, is_panning, _current_win_name
    global _zoomed_cache, _cached_scale, _view_buffer, _cached_win_size

    _current_win_name = win_name
    current_img_path = img_path
    current_img_basename = os.path.basename(img_path)
    # 每张图片初始化为 1:1 视图
    zoom_scale = 1.0
    pan_offset_x = 0
    pan_offset_y = 0
    is_panning = False
    _last_highlighted = -2  # 重置高亮状态
    _invalidate_cache()  # 清空缩放缓存

    img = common.imread_unicode(img_path)
    if img is None:
        print(f"[WARN] 无法读取图片: {img_path}")
        return {'boxes': [], 'skipped': True, 'finished': False, 'img_path': img_path}

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    # 如果有上次记住的窗口尺寸，优先恢复
    if _last_window_size:
        cv2.resizeWindow(win_name, *_last_window_size)
    else:
        # 否则按默认规则缩放到合适大小
        h, w = img.shape[:2]
        if w > 1200 or h > 800:
            scale = min(1200 / w, 800 / h)
            cv2.resizeWindow(win_name, int(w * scale), int(h * scale))

    img_original = img.copy()
    original_boxes = [[int(b[0]), int(b[1]), int(b[2]), int(b[3]),
                       int(b[4]) if len(b) >= 5 else 1,
                       float(b[5]) if len(b) >= 6 else 0.0]
                      for b in box_data]
    new_boxes = []
    deleted_indices = []
    selected_box = -1
    drawing = False

    cv2.setMouseCallback(win_name, _edit_box_callback)
    _redraw_image()

    result = {
        'boxes': [], 'skipped': False, 'finished': False, 'img_path': img_path,
        'original_boxes': [],    # 原始检测框（原始坐标+类别+置信度）
        'deleted_boxes': [],     # 被删除的误检框
        'added_boxes': [],       # 人工新增的漏检框
        'class_changed': [],     # 类别被修正的框 (原始类别 → 新类别)
        'original_counts': {'total': 0, 'live': 0, 'dead': 0},  # 原始各类别数量
        'final_counts': {'total': 0, 'live': 0, 'dead': 0},     # 校正后各类别数量
    }
    # 保存原始检测框的快照
    for b in original_boxes:
        result['original_boxes'].append(list(b))

    def commit_result():
        """把当前图上的框与编辑统计写入 result（S/Q/关闭窗口统一调用）"""
        final_boxes = _get_current_boxes()
        # 只保留坐标和类别
        result['boxes'] = [[int(b[0]), int(b[1]), int(b[2]), int(b[3]), int(b[4])]
                           for b in final_boxes]

        # ---- 统计编辑操作 ----
        # 被删除的框（误检）
        for i in deleted_indices:
            b = original_boxes[i]
            result['deleted_boxes'].append({
                'xmin': int(b[0]), 'ymin': int(b[1]), 'xmax': int(b[2]), 'ymax': int(b[3]),
                'class': int(b[4]), 'confidence': float(b[5]) if len(b) > 5 else 0.0,
            })
        # 新增的框（漏检）
        for b in new_boxes:
            result['added_boxes'].append({
                'xmin': int(b[0]), 'ymin': int(b[1]), 'xmax': int(b[2]), 'ymax': int(b[3]),
                'class': int(b[4]),
            })
        # 类别被修正的框（原始类别≠最终类别）
        for i, b in enumerate(original_boxes):
            if i not in deleted_indices:
                orig_cls = int(b[4])
                for fb in result['boxes']:
                    if (abs(int(b[0]) - fb[0]) <= 2 and abs(int(b[1]) - fb[1]) <= 2 and
                        abs(int(b[2]) - fb[2]) <= 2 and abs(int(b[3]) - fb[3]) <= 2):
                        if orig_cls != fb[4]:
                            result['class_changed'].append({
                                'xmin': int(b[0]), 'ymin': int(b[1]),
                                'xmax': int(b[2]), 'ymax': int(b[3]),
                                'from_class': orig_cls, 'to_class': fb[4],
                                'confidence': float(b[5]) if len(b) > 5 else 0.0,
                            })
                        break
        # 原始统计
        for b in original_boxes:
            result['original_counts']['total'] += 1
            if int(b[4]) == 0:
                result['original_counts']['live'] += 1
            else:
                result['original_counts']['dead'] += 1
        # 校正后统计
        for fb in result['boxes']:
            result['final_counts']['total'] += 1
            if int(fb[4]) == 0:
                result['final_counts']['live'] += 1
            else:
                result['final_counts']['dead'] += 1

    while True:
        # 必须在 imshow 之前检测：imshow 会自动重建已关闭的窗口，
        # 否则点击右上角 X 后会被误判为窗口仍然可见。
        try:
            window_visible = cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            window_visible = False
        if not window_visible:
            result['finished'] = True
            commit_result()
            break

        cv2.imshow(win_name, img)
        k = cv2.waitKey(1) & 0xFF

        if k == 27:  # ESC - 跳过此图（仍记录原始统计，便于断点导出）
            commit_result()
            result['skipped'] = True
            break
        elif k == ord('q') or k == ord('Q'):  # 保存当前图并结束整个标注会话
            result['finished'] = True
            commit_result()
            break
        elif k == ord('s') or k == ord('S'):  # 保存并进入下一张
            commit_result()
            break
        elif k == ord('r') or k == ord('R'):  # 删除框
            _remove_selected_box()
        elif k == ord('0'):  # 设为活孢囊
            _change_selected_class(0)
        elif k == ord('1'):  # 设为死孢囊
            _change_selected_class(1)
        elif k == ord('+') or k == ord('='):  # 放大
            _zoom_at_center(ZOOM_STEP)
            _redraw_image()
        elif k == ord('-'):  # 缩小
            _zoom_at_center(1.0 / ZOOM_STEP)
            _redraw_image()

    # 记住当前窗口尺寸，供下一张图片恢复
    # 用户可能已点击窗口 X，此时这些调用会抛异常，需要安全处理
    try:
        rect = cv2.getWindowImageRect(win_name)
        if rect is not None:
            _, _, w, h = rect
            _last_window_size = (w, h)
    except cv2.error:
        pass
    try:
        cv2.destroyWindow(win_name)
    except cv2.error:
        pass
    return result


def convert_to_yolo_format(boxes, img_width, img_height):
    """
    将绝对坐标框转为 YOLO 格式（归一化坐标）
    boxes: [[xmin, ymin, xmax, ymax, class_id], ...]
    Returns: [[class_id, x_center, y_center, width, height], ...]
    """
    yolo_boxes = []
    for box in boxes:
        xmin, ymin, xmax, ymax, cls_id = box
        x_center = ((xmin + xmax) / 2.0) / img_width
        y_center = ((ymin + ymax) / 2.0) / img_height
        bw = (xmax - xmin) / img_width
        bh = (ymax - ymin) / img_height
        yolo_boxes.append([cls_id, x_center, y_center, bw, bh])
    return yolo_boxes


def _safe_pct(numer, denom, default="N/A"):
    """安全计算百分比"""
    if denom and denom > 0:
        return f"{numer / denom * 100:.2f}%"
    return default


def export_yolo_dataset(annotated_data, output_dir, project_id="retrain_dataset", global_stats=None):
    """
    将标注结果导出为 YOLOv5 训练格式，同时生成详细的批次识别统计报告。

    annotated_data: list of dict, 每个 dict:
        {'img_path', 'boxes', 'skipped', 'original_boxes', 'deleted_boxes',
         'added_boxes', 'class_changed', 'original_counts', 'final_counts'}
    global_stats: 全局统计汇总 dict（来自 retrain_workflow）
    """
    if not annotated_data:
        return False, {}, "", "", ""

    # 过滤掉跳过的图片
    valid_data = [d for d in annotated_data if not d.get('skipped', False)]
    if not valid_data:
        return False, {}, "", "", ""

    import random

    dataset_dir = os.path.join(output_dir, project_id)
    for split in ('train', 'val'):
        os.makedirs(os.path.join(dataset_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, "labels", split), exist_ok=True)

    # 固定随机种子按图片划分 20% 验证集，避免同一张图同时出现在 train/val
    shuffled = list(valid_data)
    random.Random(42).shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * 0.2)) if len(shuffled) >= 5 else 0
    val_names = {os.path.basename(it['img_path']) for it in shuffled[:n_val]}

    yolo_stats = {'total_images': 0, 'total_boxes': 0, 'class_0': 0, 'class_1': 0}
    val_gt_rows = []

    for item in valid_data:
        img_path = item['img_path']
        boxes = item['boxes']

        if not os.path.exists(img_path):
            continue
        img = common.imread_unicode(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        img_basename = os.path.basename(img_path)
        split = 'val' if img_basename in val_names else 'train'
        images_split = os.path.join(dataset_dir, "images", split)
        labels_split = os.path.join(dataset_dir, "labels", split)
        shutil.copy2(img_path, os.path.join(images_split, img_basename))

        yolo_boxes = convert_to_yolo_format(boxes, w, h)
        label_basename = os.path.splitext(img_basename)[0] + ".txt"
        with open(os.path.join(labels_split, label_basename), 'w') as f:
            for yb in yolo_boxes:
                cls_id, xc, yc, bw, bh = yb
                f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        # 验证集真值（绝对坐标），供评估模块计算 Precision / Recall
        if split == 'val':
            for b in boxes:
                val_gt_rows.append({
                    'img_name': img_basename,
                    'xmin': int(b[0]), 'ymin': int(b[1]),
                    'xmax': int(b[2]), 'ymax': int(b[3]),
                    'class': int(b[4]) if len(b) >= 5 else 1,
                })

        yolo_stats['total_images'] += 1
        yolo_stats['total_boxes'] += len(boxes)
        for b in boxes:
            cls_id = int(b[4]) if len(b) >= 5 else 1
            if cls_id == 0:
                yolo_stats['class_0'] += 1
            else:
                yolo_stats['class_1'] += 1

    # ---- 生成 dataset.yaml（train / val 真正分开）----
    yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    val_line = "images/val" if n_val else "images/train"
    yaml_content = f"""# YOLOv5 训练数据集配置
# 由 PCNCounter 修改再训练模块自动生成
# 固定随机种子自动划分 20% 图片为验证集，val 与 train 不重叠

path: {os.path.abspath(dataset_dir).replace(os.sep, '/')}
train: images/train
val: {val_line}

nc: 2
names:
  0: live_cyst
  1: dead_cyst
"""
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    # ---- 导出验证集真值，用于「结果」页评估 ----
    from nemacounter.evaluation import write_validation_gt
    write_validation_gt(val_gt_rows, os.path.join(dataset_dir, "validation_gt.csv"))

    # ---- 生成每张图片的详细校正记录 CSV ----
    detail_csv_path = os.path.join(dataset_dir, "retrain_detail.csv")
    _generate_detail_csv(annotated_data, detail_csv_path)

    # ---- 生成批次统计报告 ----
    report_path = os.path.join(dataset_dir, "batch_detection_report.txt")
    report_content = _generate_batch_report(yolo_stats, annotated_data, global_stats,
                           dataset_dir, project_id, report_path, yaml_path)

    # ---- 生成程序准确率评分单 ----
    sheet_content, sheet_path = generate_accuracy_score_sheet(global_stats, dataset_dir, project_id)

    return True, yolo_stats, report_content, sheet_content, sheet_path


def _generate_detail_csv(annotated_data, csv_path):
    """生成每张图片的详细校正记录 CSV"""
    rows = []
    for item in annotated_data:
        img_name = os.path.basename(item.get('img_path', ''))
        skipped = item.get('skipped', False)

        oc = item.get('original_counts', {})
        fc = item.get('final_counts', {})
        deleted = item.get('deleted_boxes', [])
        added = item.get('added_boxes', [])
        changed = item.get('class_changed', [])

        rows.append({
            '图片名称': img_name,
            '是否跳过': '是' if skipped else '否',
            '原始总框数': oc.get('total', 0),
            '原始活孢囊': oc.get('live', 0),
            '原始死孢囊': oc.get('dead', 0),
            '校正后总框数': fc.get('total', 0),
            '校正后活孢囊': fc.get('live', 0),
            '校正后死孢囊': fc.get('dead', 0),
            '误检删除框数': len(deleted),
            '删除活孢囊': sum(1 for d in deleted if d.get('class', 1) == 0),
            '删除死孢囊': sum(1 for d in deleted if d.get('class', 1) == 1),
            '漏检新增框数': len(added),
            '新增活孢囊': sum(1 for a in added if a.get('class', 1) == 0),
            '新增死孢囊': sum(1 for a in added if a.get('class', 1) == 1),
            '类别修正数': len(changed),
            '活→死修正': sum(1 for c in changed if c.get('from_class') == 0 and c.get('to_class') == 1),
            '死→活修正': sum(1 for c in changed if c.get('from_class') == 1 and c.get('to_class') == 0),
            '净变化(最终-原始)': (fc.get('total', 0) - oc.get('total', 0)),
        })

    if rows:
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding='utf-8-sig')


def _generate_batch_report(yolo_stats, annotated_data, global_stats,
                           dataset_dir, project_id, report_path, yaml_path):
    """生成详细的批次识别统计报告"""
    gs = global_stats or {}
    total = gs.get('total_images', 0)
    annotated = gs.get('annotated_images', 0)
    skipped = gs.get('skipped_images', 0)
    error = gs.get('error_images', 0)
    elapsed = gs.get('elapsed_formatted', '未记录')
    elapsed_s = gs.get('elapsed_seconds', 0)
    start_t = gs.get('annotate_start', '')
    end_t = gs.get('annotate_end', '')
    # 每秒处理图片数
    img_per_sec = f"{annotated / elapsed_s:.2f}" if elapsed_s > 0 and annotated > 0 else "N/A"

    # 原始和最终统计
    orig_total = gs.get('orig_total_boxes', 0)
    orig_live = gs.get('orig_live', 0)
    orig_dead = gs.get('orig_dead', 0)
    final_total = gs.get('final_total_boxes', 0)
    final_live = gs.get('final_live', 0)
    final_dead = gs.get('final_dead', 0)

    # 编辑操作统计
    del_total = gs.get('deleted_boxes', 0)
    del_live = gs.get('deleted_live', 0)
    del_dead = gs.get('deleted_dead', 0)
    add_total = gs.get('added_boxes', 0)
    add_live = gs.get('added_live', 0)
    add_dead = gs.get('added_dead', 0)
    chg_total = gs.get('class_corrected', 0)
    chg_0to1 = gs.get('class_0_to_1', 0)
    chg_1to0 = gs.get('class_1_to_0', 0)

    # 错选率 = 被删除的框(误检) / 原始检测框总数
    # 漏选率 = 新增框(漏检) / 校正后总框数
    false_pos_rate = _safe_pct(del_total, orig_total)
    false_neg_rate = _safe_pct(add_total, final_total)
    # 类别误判率 = 类别修正数 / 原始保留框数
    # 原始保留框 = orig_total - del_total
    retained_orig = orig_total - del_total
    class_err_rate = _safe_pct(chg_total, retained_orig)

    # 活孢囊相关
    false_pos_live = _safe_pct(del_live, orig_live)
    false_pos_dead = _safe_pct(del_dead, orig_dead)
    false_neg_live = _safe_pct(add_live, final_live)
    false_neg_dead = _safe_pct(add_dead, final_dead)

    # 每图平均框数
    avg_orig = f"{orig_total / annotated:.2f}" if annotated > 0 else "N/A"
    avg_final = f"{final_total / annotated:.2f}" if annotated > 0 else "N/A"

    report = f"""\
================================================================================
            PCNCounter 批次识别统计报告
================================================================================

【基本信息】
  项目名称:       {project_id}
  输出目录:       {dataset_dir}
  标注开始时间:   {start_t}
  标注完成时间:   {end_t}
  总耗时:         {elapsed}
  平均速度:       {img_per_sec} 张/秒

【图片统计】
  本批次图片总数:         {total}
  ─────────────────────────────
  已标注(保存)图片数:     {annotated}
  跳过图片数:             {skipped}
  无法读取/错误图片数:    {error}
  有效标注率:             {_safe_pct(annotated, total)}

【识别结果 - 总体对比】
                      原始检测       校正后          变化
  ────────────────────────────────────────────────────
  孢囊总数(框):        {orig_total:<13}  {final_total:<13}  {final_total - orig_total:+d}
  活孢囊数量:          {orig_live:<13}  {final_live:<13}  {final_live - orig_live:+d}
  死孢囊数量:          {orig_dead:<13}  {final_dead:<13}  {final_dead - orig_dead:+d}
  ────────────────────────────────────────────────────
  每图平均框数:        {avg_orig:<13}  {avg_final}

【误检统计 (False Positives - 模型多检了)】
  误检删除总框数:        {del_total}  (占原始检测框的 {false_pos_rate})
    ├ 误检活孢囊(被删):  {del_live}  (占原始活孢囊的 {false_pos_live})
    └ 误检死孢囊(被删):  {del_dead}  (占原始死孢囊的 {false_pos_dead})

【漏检统计 (False Negatives - 模型漏掉了)】
  漏检新增总框数:        {add_total}  (占校正后总框的 {false_neg_rate})
    ├ 漏检活孢囊(新增):  {add_live}  (占校正后活孢囊的 {false_neg_live})
    └ 漏检死孢囊(新增):  {add_dead}  (占校正后死孢囊的 {false_neg_dead})

【类别误判统计 (Classification Errors)】
  类别修正总框数:        {chg_total}  (占保留原始框的 {class_err_rate})
    ├ 活孢囊→死孢囊:     {chg_0to1}
    └ 死孢囊→活孢囊:     {chg_1to0}

【总体评估指标】
  ────────────────────────────────────────────────────
  精确率 (Precision):    模型检出的框中有多少是正确的
    总体:  原始{orig_total}框, 删除{del_total}框, 保留{orig_total - del_total}框
    = {_safe_pct(orig_total - del_total, orig_total)}  (保留/原始)

  召回率 (Recall):       真实框中有多少被模型检出
    总体:  最终{final_total}框中, 新增{add_total}框
    =(估算) {_safe_pct(final_total - add_total, final_total)}  (检出的/最终的)

  净修正率:              人工干预后框数变化
    = {_safe_pct(final_total - orig_total, orig_total)}  ({final_total - orig_total:+d} / {orig_total})

【导出文件结构】
  {dataset_dir}/
    ├── images/train/         - 训练图片 ({yolo_stats['total_images']} 张)
    ├── labels/train/         - YOLO 标注文件 ({yolo_stats['total_images']} 个)
    ├── dataset.yaml          - YOLOv5 配置文件
    ├── batch_detection_report.txt  - 本报告
    └── retrain_detail.csv    - 每张图片详细校正记录

【YOLOv5 再训练命令】
  cd yolov5/
  python train.py --data {os.path.abspath(yaml_path).replace(os.sep, '/')} \\
                  --weights yolov5s.pt --batch 16 --epochs 100

================================================================================
  报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
================================================================================
"""
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    return report


def generate_accuracy_score_sheet(global_stats, dataset_dir, project_id):
    """
    生成「程序准确率评分单」。

    评分项（均来自人工校正操作）：
      误判为包囊的数量 = 手动删除的框数（False Positive）
      漏判数量         = 手动框选补充的框数（False Negative）
      综合正确百分比   = 正确识别的包囊数 / 真实总包囊数
                       = (程序原检出 - 误判删除) / (程序原检出 - 误判删除 + 漏判新增)
                       = 1 - (修改过的包囊数量 / 总包囊数量)
    其中：
      修改过的包囊数量 = 误判删除数 + 漏判新增数
      总包囊数量(真实) = 校正后的真实总数
    """
    # 使用原始 dict 对象，便于把简易评分结果回写给调用方
    gs = global_stats if isinstance(global_stats, dict) else {}
    orig_total = gs.get('orig_total_boxes', 0)
    final_total = gs.get('final_total_boxes', 0)
    del_total = gs.get('deleted_boxes', 0)    # 误判（手动删除）
    add_total = gs.get('added_boxes', 0)      # 漏判（手动新增）
    chg_total = gs.get('class_corrected', 0)  # 类别修正

    modified = del_total + add_total                       # 修改过的包囊数量
    correct = orig_total - del_total                       # 正确识别的包囊数（TP）
    # 真实总包囊数 = 程序检出(保留) + 人工补回的漏检
    true_total = final_total if final_total > 0 else (orig_total - del_total + add_total)

    accuracy = _safe_pct(correct, true_total)              # 综合正确百分比
    modify_rate = _safe_pct(modified, true_total)          # 修改率 = 修改过的/总

    sheet = f"""\
================================================================================
                  PCNCounter 程序准确率评分单
================================================================================

【基本信息】
  项目名称:       {project_id}
  数据集目录:     {dataset_dir}
  生成时间:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

【核心评分项】
  ------------------------------------------------------------------
  1) 误判为包囊的数量（手动删除）:   {del_total} 框
  2) 漏判数量（手动框选补充）:       {add_total} 框
  3) 综合正确百分比:                 {accuracy}
      计算: 正确识别数({correct}) / 真实总包囊数({true_total})
  ------------------------------------------------------------------

【数量对比】
  程序原始检出包囊数:   {orig_total}
  校正后真实包囊总数:   {true_total}  (= 原始 - 误判删除 + 漏判新增)
  修改过的包囊总数:     {modified}  (= 误判删除 {del_total} + 漏判新增 {add_total})
  正确识别的包囊数:     {correct}

【综合正确百分比说明】
  综合正确百分比 = 正确识别的包囊数 / 真实总包囊数
                 = (真实总包囊数 - 修改过的包囊数量) / 真实总包囊数
                 = 1 - (修改过的包囊数量 / 总包囊数量)
  即: 1 - ({modified} / {true_total}) = {accuracy}

【参考指标】
  修改率(需人工干预比例) = (误判+漏判)/真实总数 = {modify_rate}
  精确率(Precision)      = 保留原始框 / 程序原检出 = {_safe_pct(orig_total - del_total, orig_total)}
  召回率(Recall)         = 检出真实框 / 真实总数   = {_safe_pct(true_total - add_total, true_total)}
  类别修正框数:          {chg_total}

================================================================================
"""
    sheet_path = os.path.join(dataset_dir, "accuracy_score_sheet.txt")
    with open(sheet_path, 'w', encoding='utf-8') as f:
        f.write(sheet)

    # 回写简易评分结果，供 GUI 在流程结束后直接弹出结果页（数值与评分单完全一致）
    gs['score_error_count'] = modified
    gs['score_true_total'] = true_total
    gs['score_accuracy'] = accuracy
    gs['score_sheet_path'] = os.path.abspath(sheet_path)
    return sheet, sheet_path


def _progress_path(input_file, project_id):
    """断点文件路径：与输入 csv 同目录，避免输出目录变化导致丢失进度"""
    base = os.path.dirname(os.path.abspath(input_file))
    stem = os.path.splitext(os.path.basename(input_file))[0]
    safe_project = ''.join(c for c in str(project_id) if c not in '\\/:*?"<>|') or 'project'
    return os.path.join(base, f".{stem}_{safe_project}_retrain_progress.json")


def _load_progress(path, input_file, project_id, total_images):
    """加载断点；输入文件/项目/图片总数任一变化则视为失效"""
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get('annotated_data'), list):
            return None
        if (data.get('input_file') != os.path.abspath(input_file)
                or data.get('project_id') != project_id
                or data.get('total_images') != total_images):
            return None
        return data
    except Exception:
        return None


def _save_progress(path, input_file, project_id, total_images, annotated_data, global_stats):
    """原子写入断点：先写临时文件再替换，避免强关时写出半截 JSON"""
    try:
        tmp = path + '.tmp'
        payload = {
            'input_file': os.path.abspath(input_file),
            'project_id': project_id,
            'total_images': total_images,
            'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'annotated_data': annotated_data,
            'global_stats': global_stats,
        }
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def _remove_progress(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


_SESSION_REGISTRY_NAME = "retrain_sessions.json"


def _session_registry_path():
    """历史会话注册表：放在用户 APPDATA，打包后也可写"""
    appdata = os.environ.get('APPDATA') or os.path.join(
        os.path.expanduser('~'), 'AppData', 'Roaming')
    folder = os.path.join(appdata, 'PCNCounter')
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, _SESSION_REGISTRY_NAME)


def _read_session_registry():
    path = _session_registry_path()
    if not os.path.exists(path):
        return []
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_session_registry(sessions):
    path = _session_registry_path()
    try:
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(sessions, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def register_retrain_session(input_file, output_dir, project_id,
                             total_images=None, completed=None):
    """登记/更新一次再训练会话，供 GUI 历史列表直接恢复路径"""
    sessions = _read_session_registry()
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    abs_input = os.path.abspath(input_file)
    project_id = str(project_id)
    output_dir = os.path.abspath(output_dir) if output_dir else ""

    for item in sessions:
        if (item.get('input_file') == abs_input
                and item.get('project_id') == project_id):
            item['output_dir'] = output_dir
            if total_images is not None:
                item['total_images'] = int(total_images)
            if completed is not None:
                item['completed'] = bool(completed)
            item['updated_at'] = now
            item.setdefault('created_at', now)
            break
    else:
        sessions.append({
            'input_file': abs_input,
            'output_dir': output_dir,
            'project_id': project_id,
            'total_images': int(total_images) if total_images is not None else 0,
            'completed': bool(completed) if completed is not None else False,
            'created_at': now,
            'updated_at': now,
        })

    _write_session_registry(sessions[-20:])
    return abs_input


def get_retrain_progress_summary(input_file, project_id):
    """返回 (已处理张数, 总张数, 是否有断点)"""
    path = _progress_path(input_file, project_id)
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, dict):
                annotated = data.get('annotated_data', [])
                done = len(annotated) if isinstance(annotated, list) else 0
                total = int(data.get('total_images') or done)
                return done, total, True
        except Exception:
            pass

    total = 0
    try:
        df = pd.read_csv(input_file, usecols=['img_id'])
        total = int(df['img_id'].nunique())
    except Exception:
        pass
    return 0, total, False


def list_retrain_sessions():
    """供 GUI 展示历史会话；自动附加当前完成进度"""
    result = []
    for item in _read_session_registry():
        input_file = item.get('input_file', '')
        if not input_file or not os.path.exists(input_file):
            continue
        done, total, has_progress = get_retrain_progress_summary(
            input_file, item.get('project_id', ''))
        if not has_progress and item.get('completed') and total:
            done = total
        entry = dict(item)
        entry['done'] = done
        entry['total'] = total or int(item.get('total_images') or 0)
        result.append(entry)
    return sorted(result, key=lambda x: x.get('updated_at', ''), reverse=True)


def retrain_workflow(input_file, output_directory, project_id, progress_callback=None, log_callback=None):
    """
    修改再训练工作流程

    参数:
        input_file: globinfo.csv 文件路径
        output_directory: 输出根目录
        project_id: 项目名称
        progress_callback: 进度回调 (current, total)
        log_callback: 日志回调 (msg, log_type)

    返回:
        (success, annotated_data, stats_summary)
        stats_summary: 批次识别统计汇总字典
    """
    def log(msg, log_type="info"):
        if log_callback:
            log_callback(msg, log_type)
        else:
            print(f"[{'INFO' if log_type=='info' else log_type.upper()}] {msg}")

    if not os.path.exists(input_file):
        log(f"文件不存在: {input_file}", "error")
        return False, [], {}

    try:
        start_time = time.time()
        df_input = pd.read_csv(input_file)
        lst_img_paths = df_input['img_id'].unique()
        total_images = len(lst_img_paths)
        log(f"加载了 {total_images} 张图片的检测结果")
        register_retrain_session(input_file, output_directory, project_id,
                                 total_images=total_images, completed=False)

        annotated_data = []
        base_dir = os.path.dirname(input_file)

        # ---- 断点续标 ----
        progress_path = _progress_path(input_file, project_id)
        progress = _load_progress(progress_path, input_file, project_id, total_images)
        done_img_ids = set()
        if progress:
            annotated_data = progress.get('annotated_data', [])
            done_img_ids = {str(d.get('img_path', '')) for d in annotated_data
                            if d.get('img_path')}
            log(f"检测到上次未完成的标注，已恢复 {len(annotated_data)} 张，将从断点继续", "info")
        else:
            if os.path.exists(progress_path):
                log("检测到旧断点与当前任务不匹配，已忽略并重新开始", "warning")
                _remove_progress(progress_path)

        # 全局统计累加器（恢复时沿用断点中的统计）
        global_stats = {
            'total_images': total_images,
            'annotated_images': 0,     # 实际标注（保存）的图片数
            'skipped_images': 0,        # 跳过的图片数
            'error_images': 0,          # 无法读取的图片数
            'orig_total_boxes': 0,      # 原始检测框总数
            'orig_live': 0,             # 原始活孢囊数
            'orig_dead': 0,             # 原始死孢囊数
            'final_total_boxes': 0,     # 校正后框总数
            'final_live': 0,            # 校正后活孢囊数
            'final_dead': 0,            # 校正后死孢囊数
            'deleted_boxes': 0,         # 误检删除数
            'added_boxes': 0,           # 漏检补充数
            'class_corrected': 0,       # 类别修正数
            'class_0_to_1': 0,          # 活→死修正数
            'class_1_to_0': 0,          # 死→活修正数
            'deleted_live': 0,          # 被删除的活孢囊数
            'deleted_dead': 0,          # 被删除的死孢囊数
            'added_live': 0,            # 新增的活孢囊数
            'added_dead': 0,            # 新增的死孢囊数
            'annotate_start': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        if progress and isinstance(progress.get('global_stats'), dict):
            global_stats.update(progress['global_stats'])
            global_stats['total_images'] = total_images

        def save_checkpoint():
            """每完成一张图就落盘，避免强制关闭时丢失之前的勾画"""
            if not _save_progress(progress_path, input_file, project_id, total_images,
                                  annotated_data, global_stats):
                log("断点保存失败，请使用 Q 键正常退出标注", "warning")

        all_images_done = True

        for idx, img_id in enumerate(lst_img_paths):
            # 解析图片路径
            if os.path.isabs(img_id) and os.path.exists(img_id):
                full_img_path = img_id
            else:
                # 相对路径：相对于 globinfo 所在目录
                full_img_path = os.path.join(base_dir, img_id)
                if not os.path.exists(full_img_path):
                    # 也尝试在 img 子目录中查找
                    alt_path = os.path.join(base_dir, 'img', img_id)
                    if os.path.exists(alt_path):
                        full_img_path = alt_path
                    else:
                        log(f"图片不存在，跳过: {img_id}", "warning")
                        global_stats['error_images'] += 1
                        annotated_data.append({
                            'img_path': full_img_path,
                            'boxes': [],
                            'skipped': True
                        })
                        save_checkpoint()
                        if progress_callback:
                            progress_callback(idx + 1, total_images)
                        continue

            if str(full_img_path) in done_img_ids:
                log(f"  已标注，跳过: {os.path.basename(full_img_path)}")
                continue

            # 只在真正打开标注窗口时更新进度，续标时不会从 1/N 重新显示
            if progress_callback:
                progress_callback(idx + 1, total_images)

            # 获取该图片的所有检测框
            img_df = df_input[df_input['img_id'] == img_id]
            box_data = []
            for _, row in img_df.iterrows():
                cls_id = int(row.get('class', 1))
                confidence = float(row.get('confidence', 0.0))
                box_data.append([
                    int(row['xmin']), int(row['ymin']),
                    int(row['xmax']), int(row['ymax']),
                    cls_id, confidence
                ])

            log(f"正在标注 ({idx+1}/{total_images}): {os.path.basename(full_img_path)}")

            result = annotate_single_image(full_img_path, box_data)
            annotated_data.append(result)

            if result.get('skipped', False):
                log(f"  跳过: {os.path.basename(full_img_path)}", "warning")
                global_stats['skipped_images'] += 1
                # 跳过的图片也要计入原始统计
                global_stats['orig_total_boxes'] += result.get('original_counts', {}).get('total', 0)
                global_stats['orig_live'] += result.get('original_counts', {}).get('live', 0)
                global_stats['orig_dead'] += result.get('original_counts', {}).get('dead', 0)
            else:
                global_stats['annotated_images'] += 1
                n_orig = len(box_data)
                n_final = len(result.get('boxes', []))
                diff = n_final - n_orig
                diff_str = f"+{diff}" if diff > 0 else str(diff)
                log(f"  保存: {os.path.basename(full_img_path)} (原始{n_orig} → 修正{n_final}, {diff_str})")

                # 累加原始统计
                oc = result.get('original_counts', {})
                global_stats['orig_total_boxes'] += oc.get('total', 0)
                global_stats['orig_live'] += oc.get('live', 0)
                global_stats['orig_dead'] += oc.get('dead', 0)
                # 累加最终统计
                fc = result.get('final_counts', {})
                global_stats['final_total_boxes'] += fc.get('total', 0)
                global_stats['final_live'] += fc.get('live', 0)
                global_stats['final_dead'] += fc.get('dead', 0)
                # 累加编辑操作统计
                deleted = result.get('deleted_boxes', [])
                added = result.get('added_boxes', [])
                changed = result.get('class_changed', [])
                global_stats['deleted_boxes'] += len(deleted)
                global_stats['added_boxes'] += len(added)
                global_stats['class_corrected'] += len(changed)
                # 统计删除框的类别分布
                for db in deleted:
                    if db.get('class', 1) == 0:
                        global_stats['deleted_live'] += 1
                    else:
                        global_stats['deleted_dead'] += 1
                # 统计新增框的类别分布
                for ab in added:
                    if ab.get('class', 1) == 0:
                        global_stats['added_live'] += 1
                    else:
                        global_stats['added_dead'] += 1
                # 统计类别修正方向
                for cc in changed:
                    if cc.get('from_class', 1) == 0 and cc.get('to_class', 1) == 1:
                        global_stats['class_0_to_1'] += 1
                    elif cc.get('from_class', 1) == 1 and cc.get('to_class', 1) == 0:
                        global_stats['class_1_to_0'] += 1

            save_checkpoint()
            if result.get('finished', False):
                all_images_done = False
                log("已保存当前图并退出标注，断点已保留；下次打开同一 CSV 和项目会从这里继续", "info")
                log("正在导出已完成的勾画结果...", "info")
                break

        elapsed_time = time.time() - start_time
        global_stats['elapsed_seconds'] = elapsed_time
        global_stats['elapsed_formatted'] = f"{int(elapsed_time // 60)}分{elapsed_time % 60:.1f}秒"
        global_stats['annotate_end'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # 导出 YOLO 格式
        log("正在导出 YOLO 训练数据集...")
        success, stats, report_content, sheet_content, sheet_path = export_yolo_dataset(
            annotated_data, output_directory, project_id, global_stats=global_stats)

        if success:
            log(f"导出完成！图片: {stats['total_images']}张, "
                f"标注框: {stats['total_boxes']}个 "
                f"(活孢囊:{stats['class_0']}, 死孢囊:{stats['class_1']})", "success")
            log(f"数据集位置: {os.path.join(output_directory, project_id)}", "info")
            if all_images_done:
                _remove_progress(progress_path)
            else:
                log("断点已保留，下次打开同一 CSV 和项目将继续未完成的图片", "success")
            register_retrain_session(input_file, output_directory, project_id,
                                     total_images=total_images, completed=all_images_done)
            # 输出关键统计
            log(f"  ── 批次统计 ──", "info")
            log(f"  总耗时: {global_stats['elapsed_formatted']}", "info")
            log(f"  误检删除: {global_stats['deleted_boxes']}框 (活:{global_stats['deleted_live']}, 死:{global_stats['deleted_dead']})", "info")
            log(f"  漏检补充: {global_stats['added_boxes']}框 (活:{global_stats['added_live']}, 死:{global_stats['added_dead']})", "info")
            log(f"  类别修正: {global_stats['class_corrected']}框 (活→死:{global_stats['class_0_to_1']}, 死→活:{global_stats['class_1_to_0']})", "info")
            # 在日志中输出完整批次报告
            log("", "info")
            log("─" * 60, "info")
            for line in report_content.split('\n'):
                if line.strip():
                    log(line.rstrip(), "info")
                else:
                    log("", "info")
            log("─" * 60, "info")
            # 输出程序准确率评分单
            log("", "info")
            log("=" * 60, "info")
            log("【程序准确率评分单】", "success")
            for line in sheet_content.split('\n'):
                if line.strip():
                    log(line.rstrip(), "info")
                else:
                    log("", "info")
            log("=" * 60, "info")
            log(f"  评分单已保存: {sheet_path}", "success")
        else:
            log(f"导出失败: {stats}", "error")

        return success, annotated_data, global_stats

    except Exception as e:
        import traceback
        traceback.print_exc()
        log(f"处理出错: {str(e)}", "error")
        return False, [], {}
