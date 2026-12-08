# from __future__ import annotations

import tkinter as tk
import tkinter.ttk as ttk
import customtkinter as CTK
from PIL import Image as PILimage
from tkinter import filedialog, messagebox
import os
import configparser
import subprocess
import webbrowser
import numpy as np
import pandas as pd
import sys
import csv
import torch
import cv2
import threading
import nemacounter.utils as utils
import nemacounter.common as common
from nemacounter.detection import detection_workflow
from nemacounter.edition import edition_workflow
from nemacounter.segmentation import PCNCounterSegmentation, add_masks_on_image, create_multicolored_masks_image
from nemacounter.deduplication import run_deduplication
from nemacounter.retrain import (retrain_workflow, list_retrain_sessions,
                                  register_retrain_session)
from nemacounter.overlay_labels import build_dataset_from_folder
import nemacounter.project_web as project_web
from nemacounter.evaluation import evaluate_globinfo

CTK.set_appearance_mode("Dark")
CTK.set_default_color_theme("green")  # 明快的绿色主题

def get_base_path():
    """获取程序基础路径，兼容打包后的 exe"""
    import sys
    if getattr(sys, 'frozen', False):
        # 打包后的 exe
        path = os.path.dirname(sys.executable)
    else:
        # 开发环境
        path = os.path.dirname(os.path.abspath(__file__))
    return path


def resource_path(relative_path):
    """定位开发目录及 PyInstaller 单文件夹中的资源"""
    candidates = []
    if getattr(sys, 'frozen', False):
        meipass = getattr(sys, '_MEIPASS', '')
        if meipass:
            candidates.append(os.path.join(meipass, relative_path))
        base = get_base_path()
        candidates.append(os.path.join(base, '_internal', relative_path))
        candidates.append(os.path.join(base, relative_path))
    else:
        candidates.append(os.path.join(get_base_path(), relative_path))
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0] if candidates else relative_path


# ============================================================
# GUI 参数持久化：所有界面设置保存到 conf/gui_settings.ini
# 打包后若程序目录不可写，自动退回到 APPDATA/PCNCounter
# ============================================================
GUI_SETTINGS_NAME = "gui_settings.ini"

# key -> (section, 默认值, 类型转换)
GUI_SETTINGS_SPEC = {
    # 硬件 / 外观 / 语言 / 模型
    'cpu':          ('GUI', 0, int),
    'gpu':          ('GUI', 1, int),
    'theme':        ('GUI', 'Dark', str),
    'scaling':      ('GUI', '100%', str),
    'language':     ('GUI', '中文', str),
    'yolo_model':   ('GUI', '', str),
    # 检测参数
    'conf':         ('GUI', 0.35, float),
    'overlap':      ('GUI', 0.3, float),
    'suppress':     ('GUI', 0.5, float),
    'overlay':      ('GUI', 1, int),
    'dedup':        ('GUI', 0, int),
    'work_mode':    ('GUI', 0, int),
    'candidates':   ('GUI', 1, int),
    'slice':        ('GUI', 0, int),
    'multiscale':   ('GUI', 0, int),
    'tta':          ('GUI', 0, int),
    'shape_prior':  ('GUI', 0, int),
    'min_box':      ('GUI', '20', str),
    'max_box':      ('GUI', '0', str),
    # 项目名称 / 路径（除临时选择外一并保存）
    'projid_detection': ('GUI', '我的项目', str),
    'projid_edition':   ('GUI', '我的项目', str),
    'projid_retrain':   ('GUI', 'retrain_dataset', str),
    'indir':        ('GUI', '', str),
    'outdir':       ('GUI', '', str),
    'edition_infile': ('GUI', '', str),
    'edition_outdir': ('GUI', '', str),
    'retrain_infile': ('GUI', '', str),
    'results_dir':  ('GUI', '', str),
    'eval_gt':      ('GUI', '', str),
}

# 仅这些参数需要点击「保存设置」才写盘
DETECTION_PARAM_SETTING_KEYS = (
    'conf', 'overlap', 'suppress', 'overlay', 'dedup', 'work_mode',
    'candidates', 'slice', 'multiscale', 'tta', 'shape_prior',
    'min_box', 'max_box',
)


def _gui_settings_paths():
    """返回 (首选路径, 备用路径)"""
    primary = os.path.join(get_base_path(), 'conf', GUI_SETTINGS_NAME)
    appdata = os.environ.get('APPDATA') or os.path.join(
        os.path.expanduser('~'), 'AppData', 'Roaming')
    fallback = os.path.join(appdata, 'PCNCounter', GUI_SETTINGS_NAME)
    return primary, fallback


def load_gui_settings():
    """读取 GUI 设置；文件不存在或损坏时返回全默认值"""
    values = {k: spec[1] for k, spec in GUI_SETTINGS_SPEC.items()}
    primary, fallback = _gui_settings_paths()
    for path in (primary, fallback):
        if not os.path.exists(path):
            continue
        try:
            parser = configparser.RawConfigParser()
            parser.read(path, encoding='utf-8')
            for key, (section, default, caster) in GUI_SETTINGS_SPEC.items():
                if not parser.has_option(section, key):
                    continue
                raw = parser.get(section, key)
                try:
                    values[key] = caster(raw)
                except (TypeError, ValueError):
                    values[key] = default
        except Exception:
            pass
        break
    return values


def save_gui_settings(values):
    """原子写入 GUI 设置，返回实际写入的路径；失败返回 None"""
    primary, fallback = _gui_settings_paths()
    for path in (primary, fallback):
        try:
            folder = os.path.dirname(path)
            os.makedirs(folder, exist_ok=True)
            parser = configparser.RawConfigParser()
            parser['GUI'] = {}
            for key in GUI_SETTINGS_SPEC:
                parser['GUI'][key] = str(values.get(key, GUI_SETTINGS_SPEC[key][1]))
            tmp = path + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                parser.write(f)
            os.replace(tmp, path)
            return path
        except Exception:
            continue
    return None


TOOLTIPS = {
    'cn': {
        'conf': '''置信度阈值 (0~1)：模型判定「这是包囊」的最低把握。
调高 → 只留把握大的框，误检减少，但模糊/深色包囊更容易漏检；
调低 → 框变多、召回提高，碎屑误检也随之增加。默认 0.35。''',
        'overlap': '''重叠度阈值 IoU (0~1)：YOLO 内部 NMS 的去重标准，两框重叠超过该值只保留置信度高的。
调高 → 允许更多相邻框存在，密集包囊不易被合并，但可能出现重复框；
调低 → 去重更激进，挨得很近的两个包囊可能被合成一个。默认 0.3。''',
        'suppress': '''跨类别抑制 IoU (0~1)：合并整图/切片/多尺度结果时删除高重叠框，与上面 YOLO 的 NMS 相互独立。
调高 → 保留更多框（少误删），但可能出现套框；
调低 → 去重更狠，密集区域可能少算。默认 0.5。''',
        'overlay': '''保存叠加图：开启后在输出目录 img/bounding_boxes 生成带检测框的图片，便于肉眼核对漏检/误检。
关闭 → 不生成图片，速度略快。''',
        'dedup': '''跨图片去重：比对特征，把多张照片里重复拍摄到的同一包囊只计一次。
开启 → 多视角拍摄时统计更准，但会额外耗时，也可能把外观相似的不同包囊误判为重复；
默认关闭，单张图/无重复拍摄时不需要开。''',
        'candidates': '''显示低置信候选框：置信度介于 0.15 与当前置信度阈值之间的框，用同类别颜色的细虚线加「?」画在叠加图上供人工复核。
这些框不写入 globinfo.csv、不计入活/死数量，另存为 *_candidates.csv。''',
        'slice': '''切片推理：把原图切成 640px 的重叠小块逐块推理，再把框坐标平移回原图统一去重。
开启 → 小目标、贴碎屑目标更易检出，召回提高，耗时约增至 2~3 倍；
关闭 → 速度最快。漏检多时建议开启。''',
        'multiscale': '''多尺度推理：同一张图按 0.75× / 1.0× / 1.25× 三种尺度各推理一次再合并。
开启 → 对不同大小的包囊更稳健、漏检减少，耗时约 3 倍；
与切片、TTA 同时开启会更慢。''',
        'tta': '''水平翻转 TTA：把图左右镜像后再推理一次，框坐标翻回原图后合并。
开启 → 对贴边缘、单侧遮挡或阴影偏一侧的目标略有帮助，耗时翻倍；
包囊近似圆形，通常收益最小，建议最后再试。''',
        'shape_prior': '''形状先验过滤：按长宽比与棕褐色比例给框打分，开启后删除长宽比 > 2.5 的细长框（根须/碎屑）。
开启 → 细长误检减少；但规则基于当前拍摄条件，换设备/光照时可能误删，
建议对照验证集 Recall 决定是否开启。''',
        'min_box': '''最小边长 (px)：框的短边小于该值就丢弃，单位为原图像素，0 = 不限制。
调大 → 过滤更多小碎屑误检，但真实小包囊也会被删；
调小或设为 0 → 保留所有小框。默认 20，约 10px 的小框会被滤掉。''',
        'max_box': '''最大边长 (px)：框的长边大于该值就丢弃，0 = 不限制。
调大 → 几乎不影响结果；调小 → 会删掉大包囊，需谨慎。默认 0（不限制）。''',
    },
    'en': {
        'conf': '''Confidence threshold (0~1): minimum score for a box to be kept.
Higher → fewer false positives, but dark/blurry cysts are more likely missed;
Lower → more boxes and higher recall, with more debris false positives. Default 0.35.''',
        'overlap': '''YOLO NMS IoU (0~1): boxes overlapping above this are merged, keeping the higher-score one.
Higher → more adjacent boxes survive (duplicates may appear);
Lower → more aggressive merging (nearby cysts may collapse into one). Default 0.3.''',
        'suppress': '''Cross-class suppression IoU (0~1): removes highly overlapping boxes when merging full-image / sliced / multi-scale results. Independent of NMS above.
Higher → keep more boxes (nested boxes may appear);
Lower → stronger de-duplication (dense areas may be undercounted). Default 0.5.''',
        'overlay': '''Save overlay images: when on, writes images with boxes into img/bounding_boxes for visual checks.
Off → no images generated, slightly faster.''',
        'dedup': '''Cross-image deduplication: removes the same cyst photographed in multiple images.
On → more accurate counts for repeated shots, slower, may merge similar-looking different cysts.
Default off; not needed for single images with no repeated shots.''',
        'candidates': '''Show low-confidence candidates: boxes scoring between 0.15 and the current confidence threshold are drawn as dashed same-color boxes with "?" for review.
They are excluded from globinfo.csv and counts, and saved to *_candidates.csv instead.''',
        'slice': '''Sliced inference: split the image into overlapping 640px tiles, infer each, then map boxes back and de-duplicate.
On → better recall for small / occluded cysts, about 2~3x slower;
Off → fastest. Enable when many cysts are missed.''',
        'multiscale': '''Multi-scale inference: run at 0.75x / 1.0x / 1.25x and merge.
On → more robust to cyst size, fewer misses, roughly 3x slower;
combining with slicing / TTA is slower still.''',
        'tta': '''Horizontal-flip TTA: infer once more on the mirrored image, then map boxes back.
On → helps edge-truncated or one-sided-occluded targets, doubles the time;
cysts are nearly round, so this usually helps least — try it last.''',
        'shape_prior': '''Shape-prior filter: scores boxes by aspect ratio and brown color; when on, removes boxes with aspect ratio > 2.5 (roots / debris).
On → fewer elongated false positives; rules depend on current lighting / device,
so validate with validation-set Recall before enabling.''',
        'min_box': '''Min box side (px): boxes whose shorter side is below this are dropped. Pixels in the original image, 0 = no limit.
Higher → removes more small debris but also real small cysts;
Lower / 0 → keeps all small boxes. Default 20.''',
        'max_box': '''Max box side (px): boxes whose longer side exceeds this are dropped. 0 = no limit.
Higher → almost no effect; Lower → large cysts get removed, use with care. Default 0.''',
    },
}


def get_tooltip(key, lang='中文'):
    return TOOLTIPS['en' if lang == 'English' else 'cn'].get(key, key)


_TOOLTIP_STATE = {'win': None, 'key': None, 'lang': None, 'bound': False}
_TOOLTIP_TARGETS = []      # [(widget, key)]
_TOOLTIP_GUI = {'ref': None}


def hide_tooltip():
    """关闭当前提示框（全局单例）"""
    w = _TOOLTIP_STATE['win']
    if w is not None:
        try:
            w.destroy()
        except Exception:
            pass
    _TOOLTIP_STATE['win'] = None
    _TOOLTIP_STATE['key'] = None


def show_tooltip(key, x, y):
    """在屏幕坐标 (x, y) 附近显示参数说明；同一参数/语言不重复创建"""
    gui = _TOOLTIP_GUI['ref']
    if gui is None:
        return
    lang = gui.lang_var.get()
    if (_TOOLTIP_STATE['win'] is not None
            and _TOOLTIP_STATE['key'] == key
            and _TOOLTIP_STATE['lang'] == lang):
        return
    hide_tooltip()
    try:
        root = _TOOLTIP_TARGETS[0][0].winfo_toplevel()
        win = tk.Toplevel(root)
        win.wm_overrideredirect(True)
        win.wm_attributes('-topmost', True)
        lbl = tk.Label(win, text=get_tooltip(key, lang),
                       justify='left', wraplength=340,
                       bg='#FFF9E6', fg='#222222', relief='solid', bd=1,
                       padx=10, pady=8, font=('Microsoft YaHei', 10))
        lbl.pack()
        win.wm_geometry(f'+{x + 14}+{y + 14}')
        _TOOLTIP_STATE['win'] = win
        _TOOLTIP_STATE['key'] = key
        _TOOLTIP_STATE['lang'] = lang
    except Exception as e:
        hide_tooltip()
        try:
            import sys as _sys
            if _sys.stderr:
                _sys.stderr.write('[tooltip] %r\n' % (e,))
        except Exception:
            pass


def tooltip_on_motion(event):
    """根窗口鼠标移动时按坐标命中参数控件，显示或隐藏说明"""
    x, y = event.x_root, event.y_root
    hit = None
    for w, key in _TOOLTIP_TARGETS:
        try:
            if not w.winfo_viewable():
                continue
            wx, wy = w.winfo_rootx(), w.winfo_rooty()
            if wx <= x <= wx + w.winfo_width() and wy <= y <= wy + w.winfo_height():
                hit = key
                break
        except Exception:
            continue
    if hit is None:
        hide_tooltip()
    else:
        show_tooltip(hit, x, y)


def reset_tooltips():
    """切换 / 重建页面时清理旧控件引用"""
    hide_tooltip()
    _TOOLTIP_TARGETS.clear()


def register_tooltip(widget, key, gui):
    """登记一个需要悬停说明的参数控件"""
    _TOOLTIP_TARGETS.append((widget, key))
    _TOOLTIP_GUI['ref'] = gui
    if not _TOOLTIP_STATE['bound']:
        try:
            # 绑定在根窗口的 Motion 上，避免 CTk 控件内部事件转发的干扰
            widget.winfo_toplevel().bind_all('<Motion>', tooltip_on_motion, add='+')
            _TOOLTIP_STATE['bound'] = True
        except Exception:
            pass


class PCNCounterGUI:

    def __init__(self):
        self.root = CTK.CTk()
        self._app_icon_path = resource_path(os.path.join('conf', 'icon.ico'))
        self._set_window_icon(self.root)
        self._settings = load_gui_settings()
        self.project_root = project_web.project_root(get_base_path())

        self.nb_wanted_cpu = CTK.IntVar(value=self._settings['cpu'])
        self.use_GPU = CTK.IntVar(value=self._settings['gpu'])
        self.scaling_var = CTK.StringVar(value=self._settings['scaling'])
        self.theme_var = CTK.StringVar(value=self._settings['theme'])
        self.yolo_model_var = CTK.StringVar(value=self._settings['yolo_model'])
        self.lang_var = CTK.StringVar(value=self._settings['language'])  # 语言设置
        self.fpath_segany = ""
        self.confslid_var = CTK.DoubleVar(value=self._settings['conf'])
        self.overslid_var = CTK.DoubleVar(value=self._settings['overlap'])
        self.add_overlay_var = CTK.IntVar(value=self._settings['overlay'])
        self.dedup_var = CTK.IntVar(value=self._settings['dedup'])  # 去重开关
        self.work_mode_var = CTK.IntVar(value=self._settings['work_mode'])  # 0=普通, 1=统计
        self.default_conf_thresh = self._settings['conf']
        self.default_overlap_val = self._settings['overlap']
        self.default_suppress_val = self._settings['suppress']  # 跨类别抑制 IoU
        self.show_candidates_var = CTK.IntVar(value=self._settings['candidates'])
        self.slice_var = CTK.IntVar(value=self._settings['slice'])
        self.multiscale_var = CTK.IntVar(value=self._settings['multiscale'])
        self.tta_var = CTK.IntVar(value=self._settings['tta'])
        self.shape_prior_var = CTK.IntVar(value=self._settings['shape_prior'])
        self.suppressslid_var = CTK.DoubleVar(value=self._settings['suppress'])
        self.min_box_var = CTK.StringVar(value=self._settings['min_box'])
        self.max_box_var = CTK.StringVar(value=self._settings['max_box'])
        self.eval_gt_var = CTK.StringVar(value=self._settings['eval_gt'])
        self.projid_detection_var = CTK.StringVar(value=self._settings['projid_detection'])
        self.seg_overlay_var = CTK.IntVar(value=self._settings['overlay'])
        self._settings_save_job = None
        self._settings_traces_bound = False
        self._settings_saving = False
        self._detection_settings_dirty = False
        self._detection_settings_traces_bound = False
        self._save_settings_button = None
        self._detection_params_collapsed = True
        self._work_mode_collapsed = True

        # 启动时应用外观设置
        try:
            CTK.set_appearance_mode(self._settings['theme'])
            scale = int(str(self._settings['scaling']).replace('%', '')) / 100
            if scale > 0:
                CTK.set_widget_scaling(scale)
        except Exception:
            pass

        # 存储各标签页的变量
        self.detection_vars = {
            'indir': CTK.StringVar(value=self._settings['indir']),
            # 输出目录固定为程序根目录下的 project
            'outdir': CTK.StringVar(value=self.project_root),
            'indir_label': None,
            'outdir_label': None,
        }
        self.edition_vars = {
            'infile': CTK.StringVar(value=self._settings['edition_infile']),
            'outdir': CTK.StringVar(value=self._settings['edition_outdir']),
            'projid': CTK.StringVar(value=self._settings['projid_edition']),
        }
        self.segmentation_vars = {}
        self.retrain_vars = {
            'infile': CTK.StringVar(value=self._settings['retrain_infile']),
            'projid': CTK.StringVar(value=self._settings['projid_retrain']),
        }
        self.results_dir_var = CTK.StringVar(value=self._settings['results_dir'])  # 检测结果目录变量
        self.stats_labels = {}  # 统计标签
        self._current_glob_df = None  # 当前 globinfo 数据框
        self._current_result_dir = None  # 当前结果目录
        self._img_id_column_index = -1  # globinfo 中 img_id 列索引
        self._summary_img_id_column_index = -1  # summary 中 img_id 列索引
        
        # 翻译字典
        self.strings = {
            'cn': {
                # 主窗口
                'app_title': 'PCNCounter 马铃薯孢囊线虫检测工具',
                'subtitle': '马铃薯孢囊线虫检测与分割工具',
                
                # 侧边栏 - 硬件设置
                'hardware_settings': '硬件设置',
                'enable_gpu': '启用 GPU（如可用）',
                'cpu_cores': 'CPU 核心数(处理速度)',
                'cpu_hint': '值越大处理越快',
                
                # 侧边栏 - 外观设置
                'appearance_settings': '外观设置',
                'theme_mode': '主题模式:',
                'ui_scale': '界面缩放:',
                
                # 侧边栏 - 模型设置
                'model_settings': '模型设置',
                'select_yolo_model': '选择 YOLO 模型:',
                'no_model_warning': 'models 目录中未找到 YOLO 模型文件。',
                'missing_model_warning': '缺少分割模型文件。请将模型路径添加到 conf/config.ini 文件中。',
                'no_config_warning': '未找到配置文件',
                
                # 语言设置
                'language_settings': '语言设置',
                'select_language': '选择语言:',
                
                # 标签页
                'tab_detection': '目标检测',
                'tab_edition': '手动编辑',
                'tab_segmentation': '目标分割',
                'tab_results': '📊 检测结果',
                'tab_docs': '📖 文档',
                
                # 目标检测选项卡
                'detection_intro': '📷 目标检测功能介绍\n本功能使用深度学习模型自动识别图像中的马铃薯孢囊线虫（活孢囊/死孢囊）。\n选择包含待检测图像的文件夹，设置检测参数后开始检测，\n结果固定保存在程序根目录 project 下，并自动汇总到结果网页。',
                'project_settings': '项目设置',
                'project_name': '项目名称:',
                'project_placeholder': '输入项目名称',
                'default_project': '我的项目',
                'io_settings': '输入输出设置',
                'input_dir': '输入图像目录:',
                'output_dir': '输出目录:',
                'select_dir': '选择目录',
                'not_selected': '未选择',
                'open_results_page': '查看项目汇总',
                'result_root_hint': '结果目录：{}',
                'save_settings': '保存设置',
                'settings_saved': '检测参数已保存到设置文件。',
                'settings_save_failed': '设置保存失败，请检查程序目录权限。',
                'select_input_dir_first': '请先选择输入图像目录。',
                'web_index_saved': '结果页面已更新：{}',
                'detection_params': '检测参数',
                'confidence_threshold': '置信度阈值(Confidence)',
                'confidence_hint': '值越高检测越严格',
                'overlap_threshold': '重叠度阈值(IoU)',
                'suppress_threshold': '跨类别抑制 IoU',
                'suppress_hint': '值越大保留越多框',
                'min_box_size': '最小边长(px)',
                'max_box_size': '最大边长(px)',
                'box_size_hint': '单位：原图像素；0 = 不限制（短边≥最小、长边≤最大）',
                'show_candidates': '显示低置信候选框（虚线，不计入统计）',
                'slice_infer': '切片推理（高召回，较慢）',
                'multi_scale': '多尺度推理',
                'tta_switch': '水平翻转 TTA',
                'shape_prior': '形状先验过滤（去除细长杂质）',
                'eval_btn': '用验证集评估',
                'select_gt_file': '选择验证集真值 CSV',
                'eval_title': '验证集评估结果',
                'eval_no_gt': '请先选择验证集真值 CSV（validation_gt.csv）。',
                'eval_no_results': '请先在「结果」页加载检测结果目录。',
                'overlap_hint': '用于去除重复检测框',
                'save_overlay': '保存带检测框的图像副本(可视化结果)',
                'dedup_cross_images': '跨图片孢囊去重(排除重复拍摄的同一孢囊)',
                'work_mode_label': '工作模式:',
                'work_mode_normal': '普通模式',
                'work_mode_statistics': '统计模式',
                'work_mode_normal_hint': '检测输入目录下所有图片',
                'work_mode_statistics_hint': '按一级子目录分别检测并统计',
                'progress': '处理进度',
                'waiting': '等待开始...',
                'preparing': '准备处理...',
                'detecting': '正在检测: {}/{}',
                'detection_complete': '检测完成！',
                'start_detection': '开始检测',
                
                # 手动编辑选项卡
                'edition_intro': '✏️ 手动编辑功能介绍\n本功能用于对检测结果进行人工校正修正。\n加载检测结果后，可在弹出的窗口中绘制新的检测框(添加漏检目标)\n或按R键删除误检目标。编辑完成后自动保存修正结果。',
                'globinfo_file': 'globinfo 文件(检测结果):',
                'select_file': '选择文件',
                'operation_instructions': '操作说明',
                'op_draw_box': '• 左键拖拽: 绘制新的检测框',
                'op_delete_box': '• R 键: 删除悬停的检测框',
                'op_save': '• S 键: 保存并退出',
                'op_cancel': '• ESC 键: 放弃更改并退出',
                'processing': '正在处理: {}/{}',
                'processing_complete': '处理完成！',
                'start_edition': '开始手动编辑',
                
                # 目标分割选项卡
                'segmentation_intro': '🔬 目标分割功能介绍\n本功能对检测到的孢囊进行精细分割，计算每个孢囊的精确面积。\n分割结果会更新到 globinfo.csv 文件中，增加 \'surface\' 列记录每个孢囊的像素面积，\n便于后续进行更精确的统计分析。',
                'input_settings': '输入设置',
                'output_settings': '输出设置',
                'save_mask_overlay': '保存带分割掩码的图像副本(可视化分割结果)',
                'start_segmentation': '开始分割',
                
                # 文档选项卡
                'doc_list': '文档列表',
                'guide_cn': '📖 中文用户指南',
                'guide_en': '📄 English Guide',
                'readme': 'ℹ️ 项目说明',
                'select_doc_hint': '请从左侧选择要查看的文档',
                'doc_hint': '👈 点击左侧文档列表中的按钮\n   即可在此查看文档内容',
                
                # 检测结果选项卡
                'results_intro': '📊 检测结果查看\n选择包含检测结果的目录，加载后可以查看 _globinfo.csv 和 _summary.csv 的内容。',
                'select_result_dir': '选择检测结果目录:',
                'load_results': '加载结果',
                'globinfo_data': '详细检测结果 (globinfo)',
                'summary_data': '统计汇总 (summary)',
                'no_data': '暂无数据',
                'load_hint': '请先选择检测结果目录并点击"加载结果"按钮',
                'total_detections': '总检测数',
                'live_cysts': '活孢囊',
                'dead_cysts': '死孢囊',
                'images_processed': '处理图片数',
                'statistics': '统计信息',
                
                # 消息框
                'warning': '警告',
                'error': '错误',
                'success': '成功',
                'info': '提示',
                'select_model_first': '请在开始分析前选择一个 YOLO 模型。',
                'output_exists': '文件夹 \'{}\' 已存在。',
                'select_dirs_first': '请在开始分析前选择输入和输出目录。',
                'detection_success': '检测执行成功。',
                'detection_error': '程序执行过程中发生错误：',
                'edition_complete': '手动编辑处理完成。',
                'segmentation_complete': '目标分割处理完成。',
                'provide_globinfo': '请提供输入的 *globinfo.csv 文件。',
                'provide_output_dir': '请提供输出目录。',
                'no_globinfo_selected': '未选择 *globinfo.csv 文件。请在开始分析前选择一个文件。',
                
                # 修改再训练选项卡
                'tab_retrain': '修改再训练',
                'retrain_intro': '🔄 修改再训练功能介绍\n本功能用于对检测结果进行人工校正，并导出为 YOLOv5 训练格式。\n加载检测结果的 globinfo.csv 文件后，逐一审查每张图片的检测框：\n• 删除误检框 (R键)\n• 新增漏检框 (左键拖拽)\n• 修正框类别 (0=活孢囊, 1=死孢囊)\n完成后自动导出为 YOLOv5 训练目录结构（images/ + labels/ + dataset.yaml）。',
                'retrain_op_title': '操作说明',
                'retrain_op_draw': '• 左键拖拽: 绘制新框 (默认死孢囊)',
                'retrain_op_delete': '• R 键: 删除悬停的框',
                'retrain_op_class0': '• 0 键: 设为活孢囊',
                'retrain_op_class1': '• 1 键: 设为死孢囊',
                'retrain_op_save': '• S 键: 保存并进入下一张',
                'retrain_op_skip': '• ESC 键: 跳过此图片',
                'retrain_op_quit': '• Q 键: 保存并退出，下次可从历史记录继续',
                'start_retrain': '开始修改再训练',
                'build_dataset_from_boxes': '从画框图片生成训练数据集',
                'build_dataset_hint': '从画框图片反向生成 YOLO 标签并划分 train/val\n绿框=活孢囊(0)，红框=死孢囊(1)；生成后目录可直接用于训练',
                'build_dataset_select_dir': '选择包含画框图片的文件夹',
                'build_dataset_no_images': '该文件夹中没有找到图片文件。',
                'build_dataset_done': '训练数据集已生成！\n\n目录: {}\n图片: {} 张（活框 {} / 死框 {}）\n训练集: {} 张\n验证集: {} 张\n\n该目录可直接用于 YOLOv5 训练。',
                'retrain_processing': '正在标注: {}/{}',
                'retrain_export': '正在导出 YOLO 训练数据集...',
                'retrain_complete': '修改再训练完成！YOLO 数据集已导出。',
                'retrain_select_input': '请选择 globinfo 文件和输出目录。',
                'retrain_stats_title': '📊 批次识别统计汇总',
                'retrain_stats_images': '图片统计',
                'retrain_stats_total': '  本批次图片总数: {}',
                'retrain_stats_annotated': '  已标注图片数: {}',
                'retrain_stats_skipped': '  跳过图片数: {}',
                'retrain_stats_time': '  总耗时: {}',
                'retrain_stats_summary': '识别结果校正汇总',
                'retrain_stats_orig': '  原始检测: {} 框 (活:{}, 死:{})',
                'retrain_stats_final': '  校正后:   {} 框 (活:{}, 死:{})',
                'retrain_stats_fp': '误检删除 (False Positive)',
                'retrain_stats_fp_detail': '  删除{}框 (活:{}, 死:{}) — 错选率: {}',
                'retrain_stats_fn': '漏检补充 (False Negative)',
                'retrain_stats_fn_detail': '  新增{}框 (活:{}, 死:{}) — 漏选率: {}',
                'retrain_stats_class': '类别修正 (Classification Error)',
                'retrain_stats_class_detail': '  修正{}框 (活→死:{}, 死→活:{})',
                'retrain_report_saved': '详细统计报告已保存至: {}',
                # 再训练完成后的简易评分结果页
                'score_title': '识别评分结果',
                'score_error': '错误数',
                'score_total': '总数',
                'score_accuracy': '正确率',
                'score_detail_note': '详细数据见：{}',
                'score_close': '关闭',
                'retrain_outdir_hint': '结果固定保存在 project 目录下：{}',
                'retrain_outdir_missing': '结果目录不可用，请检查程序目录权限。',
                'retrain_history_title': '历史标注记录',
                'retrain_history_empty': '暂无历史记录。开始一次标注后会自动记录 globinfo、输出目录和完成进度。',
                'retrain_history_item': '{} | 项目: {} | 完成: {}/{} | 更新: {}',
                'retrain_history_load': '载入',
                'retrain_history_open_dir': '打开输出目录',
                'retrain_history_loaded': '已载入历史记录: {}（{}/{}）',
            },
            'en': {
                # 主窗口
                'app_title': 'PCNCounter - Potato Cyst Nematode Detection Tool',
                'subtitle': 'Potato Cyst Nematode Detection & Segmentation Tool',
                
                # 侧边栏 - 硬件设置
                'hardware_settings': 'Hardware Settings',
                'enable_gpu': 'Enable GPU (if available)',
                'cpu_cores': 'CPU Cores (Processing Speed)',
                'cpu_hint': 'Higher value = faster processing',
                
                # 侧边栏 - 外观设置
                'appearance_settings': 'Appearance Settings',
                'theme_mode': 'Theme:',
                'ui_scale': 'UI Scale:',
                
                # 侧边栏 - 模型设置
                'model_settings': 'Model Settings',
                'select_yolo_model': 'Select YOLO Model:',
                'no_model_warning': 'No YOLO model files found in models directory.',
                'missing_model_warning': 'Segmentation model file missing. Please add model path to conf/config.ini.',
                'no_config_warning': 'Configuration file not found',
                
                # 语言设置
                'language_settings': 'Language Settings',
                'select_language': 'Select Language:',
                
                # 标签页
                'tab_detection': 'Detection',
                'tab_edition': 'Manual Edit',
                'tab_segmentation': 'Segmentation',
                'tab_results': '📊 Results',
                'tab_docs': '📖 Docs',
                
                # 目标检测选项卡
                'detection_intro': '📷 Object Detection\nThis feature uses deep learning models to automatically identify potato cyst nematodes (live/dead cysts).\nSelect a folder containing images to detect, set detection parameters, and start detection.\nResults are always saved under the program-root project folder and listed in the result webpage.',
                'project_settings': 'Project Settings',
                'project_name': 'Project Name:',
                'project_placeholder': 'Enter project name',
                'default_project': 'My Project',
                'io_settings': 'Input/Output Settings',
                'input_dir': 'Input Image Directory:',
                'output_dir': 'Output Directory:',
                'select_dir': 'Select Directory',
                'not_selected': 'Not Selected',
                'open_results_page': 'View Project Summary',
                'result_root_hint': 'Result folder: {}',
                'save_settings': 'Save Settings',
                'settings_saved': 'Detection settings saved.',
                'settings_save_failed': 'Failed to save settings. Check write permission of the program folder.',
                'select_input_dir_first': 'Please select the input image directory first.',
                'web_index_saved': 'Result page updated: {}',
                'detection_params': 'Detection Parameters',
                'confidence_threshold': 'Confidence Threshold',
                'confidence_hint': 'Higher = stricter detection',
                'overlap_threshold': 'Overlap Threshold (IoU)',
                'suppress_threshold': 'Class-conflict Suppression IoU',
                'suppress_hint': 'Higher = keep more boxes',
                'min_box_size': 'Min box side (px)',
                'max_box_size': 'Max box side (px)',
                'box_size_hint': 'Pixels in original image; 0 = no limit (short side >= min, long side <= max)',
                'show_candidates': 'Show low-confidence candidates (dashed, excluded from counts)',
                'slice_infer': 'Sliced inference (higher recall, slower)',
                'multi_scale': 'Multi-scale inference',
                'tta_switch': 'Horizontal-flip TTA',
                'shape_prior': 'Shape-prior filter (remove elongated debris)',
                'eval_btn': 'Evaluate on Validation Set',
                'select_gt_file': 'Select Validation GT CSV',
                'eval_title': 'Validation Results',
                'eval_no_gt': 'Please select validation_gt.csv first.',
                'eval_no_results': 'Please load a detection result directory first.',
                'overlap_hint': 'Removes duplicate detections',
                'save_overlay': 'Save detection overlay images (visualization)',
                'dedup_cross_images': 'Cross-image cyst deduplication (remove duplicates)',
                'work_mode_label': 'Work Mode:',
                'work_mode_normal': 'Normal',
                'work_mode_statistics': 'Statistics',
                'work_mode_normal_hint': 'Detect all images in input directory',
                'work_mode_statistics_hint': 'Detect per subdirectory with stats',
                'progress': 'Processing Progress',
                'waiting': 'Waiting...',
                'preparing': 'Preparing...',
                'detecting': 'Detecting: {}/{}',
                'detection_complete': 'Detection Complete!',
                'start_detection': 'Start Detection',
                
                # 手动编辑选项卡
                'edition_intro': '✏️ Manual Editing\nThis feature allows manual correction of detection results.\nAfter loading detection results, you can draw new detection boxes (add missed objects)\nor press R to delete false detections. Results are auto-saved after editing.',
                'globinfo_file': 'globinfo File (Detection Results):',
                'select_file': 'Select File',
                'operation_instructions': 'Operation Instructions',
                'op_draw_box': '• Left-click drag: Draw new detection box',
                'op_delete_box': '• R key: Delete hovered detection box',
                'op_save': '• S key: Save and exit',
                'op_cancel': '• ESC key: Discard changes and exit',
                'processing': 'Processing: {}/{}',
                'processing_complete': 'Processing Complete!',
                'start_edition': 'Start Manual Editing',
                
                # 目标分割选项卡
                'segmentation_intro': '🔬 Object Segmentation\nThis feature performs precise segmentation of detected cysts and calculates the exact area of each cyst.\nSegmentation results will update the globinfo.csv file with a new \'surface\' column\ncontaining pixel area for each cyst, enabling more accurate statistical analysis.',
                'input_settings': 'Input Settings',
                'output_settings': 'Output Settings',
                'save_mask_overlay': 'Save segmentation mask overlay (visualization)',
                'start_segmentation': 'Start Segmentation',
                
                # 文档选项卡
                'doc_list': 'Document List',
                'guide_cn': '📖 Chinese User Guide',
                'guide_en': '📄 English Guide',
                'readme': 'ℹ️ Project README',
                'select_doc_hint': 'Select a document from the left panel',
                'doc_hint': '👈 Click a button in the document list\n   to view its content here',
                
                # 检测结果选项卡
                'results_intro': '📊 Detection Results\nSelect a directory containing detection results to view _globinfo.csv and _summary.csv.',
                'select_result_dir': 'Detection Results Directory:',
                'load_results': 'Load Results',
                'globinfo_data': 'Detailed Results (globinfo)',
                'summary_data': 'Summary Statistics',
                'no_data': 'No data',
                'load_hint': 'Please select a detection results directory and click "Load Results"',
                'total_detections': 'Total Detections',
                'live_cysts': 'Live Cysts',
                'dead_cysts': 'Dead Cysts',
                'images_processed': 'Images Processed',
                'statistics': 'Statistics',
                
                # 消息框
                'warning': 'Warning',
                'error': 'Error',
                'success': 'Success',
                'info': 'Info',
                'select_model_first': 'Please select a YOLO model before starting analysis.',
                'output_exists': 'Folder \'{}\' already exists.',
                'select_dirs_first': 'Please select input and output directories before starting analysis.',
                'detection_success': 'Detection completed successfully.',
                'detection_error': 'An error occurred during execution:',
                'edition_complete': 'Manual editing completed.',
                'segmentation_complete': 'Segmentation completed.',
                'provide_globinfo': 'Please provide an input *globinfo.csv file.',
                'provide_output_dir': 'Please provide an output directory.',
                'no_globinfo_selected': 'No *globinfo.csv file selected. Please select a file before starting.',
                
                # Retrain tab
                'tab_retrain': 'Retrain Edit',
                'retrain_intro': '🔄 Retrain Edit\nThis feature allows manual correction of detection results and exports them as YOLOv5 training format.\nLoad a globinfo.csv file, then review each image:\n• Delete false positives (R key)\n• Add missed boxes (left-click drag)\n• Correct box class (0=live cyst, 1=dead cyst)\nAfter completion, auto-exports to YOLOv5 training structure (images/ + labels/ + dataset.yaml).',
                'retrain_op_title': 'Operation Instructions',
                'retrain_op_draw': '• Left-click drag: Draw new box (default dead)',
                'retrain_op_delete': '• R key: Delete hovering box',
                'retrain_op_class0': '• 0 key: Set to live cyst',
                'retrain_op_class1': '• 1 key: Set to dead cyst',
                'retrain_op_save': '• S key: Save and go to next',
                'retrain_op_skip': '• ESC key: Skip this image',
                'retrain_op_quit': '• Q key: Save and quit; resume later from history',
                'start_retrain': 'Start Retrain Edit',
                'build_dataset_from_boxes': 'Build Dataset from Boxed Images',
                'build_dataset_hint': 'Reverse-generate YOLO labels from boxed images and split train/val\nGreen box=live cyst(0), Red box=dead cyst(1); output folder is ready for training',
                'build_dataset_select_dir': 'Select folder containing boxed images',
                'build_dataset_no_images': 'No image files found in that folder.',
                'build_dataset_done': 'Training dataset built!\n\nFolder: {}\nImages: {} (live {} / dead {})\nTrain: {} images\nVal: {} images\n\nThe folder is ready for YOLOv5 training.',
                'retrain_processing': 'Annotating: {}/{}',
                'retrain_export': 'Exporting YOLO training dataset...',
                'retrain_complete': 'Retrain edit complete! YOLO dataset exported.',
                'retrain_select_input': 'Please select a globinfo file and output directory.',
                'retrain_stats_title': '📊 Batch Detection Statistics Summary',
                'retrain_stats_images': 'Image Statistics',
                'retrain_stats_total': '  Total images in batch: {}',
                'retrain_stats_annotated': '  Annotated images: {}',
                'retrain_stats_skipped': '  Skipped images: {}',
                'retrain_stats_time': '  Total time: {}',
                'retrain_stats_summary': 'Detection Correction Summary',
                'retrain_stats_orig': '  Original detection: {} boxes (live:{}, dead:{})',
                'retrain_stats_final': '  After correction:  {} boxes (live:{}, dead:{})',
                'retrain_stats_fp': 'False Positives (Deleted)',
                'retrain_stats_fp_detail': '  Deleted {} boxes (live:{}, dead:{}) — FP Rate: {}',
                'retrain_stats_fn': 'False Negatives (Added)',
                'retrain_stats_fn_detail': '  Added {} boxes (live:{}, dead:{}) — FN Rate: {}',
                'retrain_stats_class': 'Classification Corrections',
                'retrain_stats_class_detail': '  Corrected {} boxes (live→dead:{}, dead→live:{})',
                'retrain_report_saved': 'Detailed report saved to: {}',
                # Simple score popup after retrain
                'score_title': 'Accuracy Score',
                'score_error': 'Errors',
                'score_total': 'Total',
                'score_accuracy': 'Accuracy',
                'score_detail_note': 'Full details: {}',
                'score_close': 'Close',
                'retrain_outdir_hint': 'Results are always saved under the project folder: {}',
                'retrain_outdir_missing': 'Result folder is unavailable. Check program folder permission.',
                'retrain_history_title': 'Recent annotation sessions',
                'retrain_history_empty': 'No history yet. Starting an annotation session will record the globinfo, output directory and progress.',
                'retrain_history_item': '{} | Project: {} | Done: {}/{} | Updated: {}',
                'retrain_history_load': 'Load',
                'retrain_history_open_dir': 'Open output dir',
                'retrain_history_loaded': 'Loaded session: {} ({}/{})',
            }
        }
        
        self._bind_setting_traces()
        self.set_main_window()

    def _set_window_icon(self, window):
        """给主窗口/弹窗统一设置 conf 下的图标"""
        path = getattr(self, '_app_icon_path', '')
        if not path or not os.path.exists(path):
            return
        try:
            window.iconbitmap(path)
        except Exception:
            pass

    def _bind_setting_traces(self):
        """非检测参数仍自动保存；检测参数改为点击「保存设置」才写盘"""
        if self._settings_traces_bound:
            return
        variables = (
            self.nb_wanted_cpu, self.use_GPU, self.scaling_var, self.theme_var,
            self.yolo_model_var, self.lang_var, self.projid_detection_var,
            self.seg_overlay_var, self.eval_gt_var, self.results_dir_var,
            self.detection_vars['indir'],
            self.edition_vars['infile'], self.edition_vars['outdir'],
            self.edition_vars['projid'], self.retrain_vars['infile'],
            self.retrain_vars['projid'],
        )
        for var in variables:
            try:
                var.trace_add('write', lambda *_: self._save_settings_debounced())
            except Exception:
                pass
        self._settings_traces_bound = True

    def _bind_detection_setting_traces(self):
        """检测参数改动只点亮保存按钮，不自动写盘"""
        if self._detection_settings_traces_bound:
            return
        variables = (
            self.confslid_var, self.overslid_var, self.suppressslid_var,
            self.add_overlay_var, self.dedup_var, self.work_mode_var,
            self.show_candidates_var, self.slice_var, self.multiscale_var,
            self.tta_var, self.shape_prior_var, self.min_box_var, self.max_box_var,
        )
        for var in variables:
            try:
                var.trace_add('write', lambda *_: self._mark_detection_settings_dirty())
            except Exception:
                pass
        self._detection_settings_traces_bound = True

    def _mark_detection_settings_dirty(self):
        self._detection_settings_dirty = True
        self._update_save_settings_button_state()

    def _update_save_settings_button_state(self):
        button = getattr(self, '_save_settings_button', None)
        if button is None:
            return
        try:
            button.configure(state='normal' if self._detection_settings_dirty else 'disabled')
        except Exception:
            pass

    def _save_settings_debounced(self):
        """合并短时间内的多次改动，避免拖动滑块时频繁写盘"""
        if self._settings_saving or self._settings_save_job is None:
            try:
                self._settings_save_job = self.root.after(
                    300, lambda: self._collect_and_save_settings(False))
            except Exception:
                self._collect_and_save_settings(False)

    def _collect_and_save_settings(self, save_detection_params=False):
        """读取界面当前参数并写入配置文件；检测参数仅在手动保存时写盘"""
        self._settings_save_job = None
        if self._settings_saving:
            return False
        self._settings_saving = True
        try:
            def text(var):
                try:
                    return str(var.get())
                except Exception:
                    return ''

            projid_entry = self.detection_vars.get('projid')
            try:
                detection_project = (projid_entry.get() if projid_entry
                                     else text(self.projid_detection_var))
            except Exception:
                detection_project = text(self.projid_detection_var)

            values = {
                'cpu': self.nb_wanted_cpu.get(),
                'gpu': self.use_GPU.get(),
                'theme': text(self.theme_var),
                'scaling': text(self.scaling_var),
                'language': text(self.lang_var),
                'yolo_model': text(self.yolo_model_var),
                'conf': self.confslid_var.get(),
                'overlap': self.overslid_var.get(),
                'suppress': self.suppressslid_var.get(),
                'overlay': self.add_overlay_var.get(),
                'dedup': self.dedup_var.get(),
                'work_mode': self.work_mode_var.get(),
                'candidates': self.show_candidates_var.get(),
                'slice': self.slice_var.get(),
                'multiscale': self.multiscale_var.get(),
                'tta': self.tta_var.get(),
                'shape_prior': self.shape_prior_var.get(),
                'min_box': text(self.min_box_var),
                'max_box': text(self.max_box_var),
                'projid_detection': detection_project,
                'projid_edition': text(self.edition_vars['projid']),
                'projid_retrain': text(self.retrain_vars['projid']),
                'indir': text(self.detection_vars['indir']),
                'outdir': text(self.detection_vars['outdir']),
                'edition_infile': text(self.edition_vars['infile']),
                'edition_outdir': text(self.edition_vars['outdir']),
                'retrain_infile': text(self.retrain_vars['infile']),
                'results_dir': text(self.results_dir_var),
                'eval_gt': text(self.eval_gt_var),
            }
            if not save_detection_params:
                for key in DETECTION_PARAM_SETTING_KEYS:
                    values[key] = self._settings.get(
                        key, GUI_SETTINGS_SPEC[key][1])

            path = save_gui_settings(values)
            if path:
                self._settings = values
                return True
            return False
        except Exception:
            return False
        finally:
            self._settings_saving = False

    def _save_detection_settings(self):
        if not self._collect_and_save_settings(True):
            messagebox.showerror(self._('error'), self._('settings_save_failed'))
            return
        self._detection_settings_dirty = False
        self._update_save_settings_button_state()
        self._append_detection_log(self._('settings_saved'), "success")

    def _(self, key):
        """获取当前语言的翻译文本"""
        lang = 'en' if self.lang_var.get() == 'English' else 'cn'
        return self.strings[lang].get(key, key)
    
    def open_directory(self, var, label_obj):
        title = 'Select Directory' if self.lang_var.get() == 'English' else '选择目录'
        dpath = filedialog.askdirectory(initialdir='.', title=title)
        if dpath:
            var.set(dpath)
            label_obj.configure(text=dpath)
        else:
            var.set('')

    def open_results_page(self):
        """打开 project 目录下的任务记录网页"""
        try:
            project_web.open_index(get_base_path())
        except Exception as e:
            messagebox.showerror(self._('error'), str(e))

    def get_globinfo_fpath(self, var, label_obj):
        title = 'Select globinfo File' if self.lang_var.get() == 'English' else '选择 globinfo 文件'
        fpath = filedialog.askopenfilename(initialdir='.', title=title,
                                           filetypes=[('CSV 文件', '*_globinfo.csv'), ('CSV Files', '*.csv')])
        if fpath:
            var.set(fpath)
            label_obj.configure(text=fpath)
        else:
            var.set('')

    def open_document(self, doc_type):
        """打开相应的文档"""
        base_dir = get_base_path()
        doc_dir = os.path.join(base_dir, 'doc')
        
        doc_map = {
            'guide_cn': os.path.join(doc_dir, 'User_Guide_CN.md'),
            'guide_en': os.path.join(doc_dir, 'User_Guide_EN.md'),
            'pdf': os.path.join(doc_dir, 'pdf', 'How_to_use_PCNCounter.pdf'),
            'readme': os.path.join(doc_dir, 'Readme.md'),  # 从 doc 目录读取
        }
        
        doc_path = doc_map.get(doc_type)
        if doc_path and os.path.exists(doc_path):
            try:
                # 尝试使用系统默认程序打开
                if sys.platform == 'win32':
                    os.startfile(doc_path)
                elif sys.platform == 'darwin':  # macOS
                    subprocess.run(['open', doc_path])
                else:  # Linux
                    subprocess.run(['xdg-open', doc_path])
            except Exception as e:
                messagebox.showerror("错误", f"无法打开文档: {str(e)}")
        else:
            messagebox.showwarning("警告", f"文档不存在: {doc_path}")

    def change_appearance_mode_event(self, _):
        CTK.set_appearance_mode(self.theme_var.get())

    def change_scaling_event(self, _):
        new_scaling_float = int(self.scaling_var.get().replace("%", "")) / 100
        CTK.set_widget_scaling(new_scaling_float)

    def change_language_event(self, _):
        """切换语言时更新所有UI文本"""
        # 更新主窗口标题
        self.root.title(self._('app_title'))
        
        # 更新侧边栏文本
        self.subtitle_label.configure(text=self._('subtitle'))
        self.hardware_title.configure(text=self._('hardware_settings'))
        self.switch_GPU.configure(text=self._('enable_gpu'))
        self.label_cpu_slider.configure(text=f"{self._('cpu_cores')}: {int(self.nb_wanted_cpu.get())} - {self._('cpu_hint')}")
        self.lang_title.configure(text=self._('language_settings'))
        self.lang_label.configure(text=self._('select_language'))
        self.appearance_title.configure(text=self._('appearance_settings'))
        self.appearance_mode_label.configure(text=self._('theme_mode'))
        self.scaling_label.configure(text=self._('ui_scale'))
        self.model_title.configure(text=self._('model_settings'))
        self.yolo_label.configure(text=self._('select_yolo_model'))
        
        # 获取当前选中的标签页
        current_tab = self.tabview.get() if hasattr(self, 'tabview') else None
        cn_tabs = ["目标检测", "手动编辑", "修改再训练", "目标分割", "📊 检测结果", "📖 文档"]
        en_tabs = ["Detection", "Manual Edit", "Retrain Edit", "Segmentation", "📊 Results", "📖 Docs"]
        
        # 重新创建标签页
        self.tabview.destroy()
        self.set_central_tabview()
        
        # 恢复选中的标签
        if current_tab:
            if current_tab in cn_tabs:
                idx = cn_tabs.index(current_tab)
                self.tabview.set(en_tabs[idx] if self.lang_var.get() == "English" else cn_tabs[idx])
            elif current_tab in en_tabs:
                idx = en_tabs.index(current_tab)
                self.tabview.set(cn_tabs[idx] if self.lang_var.get() == "中文" else en_tabs[idx])
        
        # 刷新当前标签页内容
        self.refresh_current_tab()

    def set_main_window(self):
        self.root.title(self._('app_title'))
        self.root.geometry("1200x1000")
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        self.root.protocol("WM_DELETE_WINDOW", self._on_window_close)
        self.set_side_bar()
        self.set_central_tabview()
        self.root.mainloop()

    def _on_window_close(self):
        """退出前保存非检测设置；未点击保存的检测参数保持上一次保存值"""
        try:
            if self._settings_save_job is not None:
                self.root.after_cancel(self._settings_save_job)
                self._settings_save_job = None
            self._collect_and_save_settings(False)
        finally:
            self.root.destroy()
    
    def refresh_current_tab(self):
        """刷新当前标签页内容"""
        if hasattr(self, 'tabview'):
            current = self.tabview.get()
            # 根据当前标签刷新对应页面
            if current in ["目标检测", "Detection"]:
                self.set_detection_tab()
            elif current in ["手动编辑", "Manual Edit"]:
                self.set_edition_tab()
            elif current in ["修改再训练", "Retrain Edit"]:
                self.set_retrain_tab()
            elif current in ["目标分割", "Segmentation"]:
                self.set_segmentation_tab()
            elif "文档" in current or "Docs" in current:
                self.set_documentation_tab()

    def display_cpu_number(self, val):
        self.label_cpu_slider.configure(text=f"{self._('cpu_cores')}: {int(val)} - {self._('cpu_hint')}")

    def display_confidence(self, val):
        self.label_conf_slider.configure(text=f"{self._('confidence_threshold')}: {np.round(val, 2)} - {self._('confidence_hint')}")

    def display_overlap(self, val):
        self.label_overl_slider.configure(text=f"{self._('overlap_threshold')}: {np.round(val, 2)} - {self._('overlap_hint')}")

    def display_suppress(self, val):
        self.label_suppress_slider.configure(text=f"{self._('suppress_threshold')}: {np.round(val, 2)} - {self._('suppress_hint')}")

    def set_side_bar(self):
        """设置统一的侧边栏"""
        sidebar_frame = CTK.CTkFrame(master=self.root, width=220, corner_radius=0)
        sidebar_frame.grid(row=0, column=0, rowspan=4, sticky="nsew")
        
        # ===== Logo 区域 =====
        logo_label = CTK.CTkLabel(master=sidebar_frame, text="PCNCounter",
                                   font=CTK.CTkFont(size=22, weight="bold"),
                                   text_color=("#2CC985", "#2CC985"))
        logo_label.grid(row=0, column=0, padx=15, pady=(20, 5))
        
        self.subtitle_label = CTK.CTkLabel(master=sidebar_frame, text=self._('subtitle'),
                                      font=CTK.CTkFont(size=11),
                                      text_color=("gray70", "gray70"))
        self.subtitle_label.grid(row=1, column=0, padx=15, pady=(0, 15))
        
        # 分隔线
        separator1 = CTK.CTkFrame(master=sidebar_frame, height=2, fg_color=("#2CC985", "#1DB970"))
        separator1.grid(row=2, column=0, padx=15, pady=5, sticky="ew")
        
        # ===== 硬件设置 =====
        row = 3
        self.hardware_title = CTK.CTkLabel(master=sidebar_frame, text=self._('hardware_settings'),
                                      font=CTK.CTkFont(size=13, weight="bold"),
                                      anchor="w")
        self.hardware_title.grid(row=row, column=0, padx=15, pady=(10, 6), sticky="w")
        
        row += 1
        self.switch_GPU = CTK.CTkSwitch(master=sidebar_frame, variable=self.use_GPU,
                                   onvalue=1, offvalue=0, text=self._('enable_gpu'))
        self.switch_GPU.grid(row=row, column=0, padx=15, pady=(2, 6), sticky="w")
        
        row += 1
        nb_avail_cpu = utils.compute_available_cpu()
        saved_cpu = self.nb_wanted_cpu.get()
        if saved_cpu < 1 or saved_cpu > nb_avail_cpu:
            saved_cpu = max(1, nb_avail_cpu - 1)
        self.nb_wanted_cpu.set(saved_cpu)
        self.label_cpu_slider = CTK.CTkLabel(master=sidebar_frame,
                                             text=f"{self._('cpu_cores')}: {saved_cpu}",
                                             anchor="w", font=CTK.CTkFont(size=11))
        self.label_cpu_slider.grid(row=row, column=0, padx=15, pady=(4, 2), sticky="w")

        row += 1
        slider_cpu = CTK.CTkSlider(master=sidebar_frame, from_=1, to=nb_avail_cpu,
                                   number_of_steps=nb_avail_cpu, variable=self.nb_wanted_cpu,
                                   command=self.display_cpu_number)
        slider_cpu.set(saved_cpu)
        slider_cpu.grid(row=row, column=0, padx=15, pady=(0, 10), sticky="ew")
        
        # 分隔线
        row += 1
        separator2 = CTK.CTkFrame(master=sidebar_frame, height=2, fg_color=("#2CC985", "#1DB970"))
        separator2.grid(row=row, column=0, padx=15, pady=5, sticky="ew")
        
        # ===== 语言设置 =====
        row += 1
        self.lang_title = CTK.CTkLabel(master=sidebar_frame, text=self._('language_settings'),
                                       font=CTK.CTkFont(size=13, weight="bold"),
                                       anchor="w")
        self.lang_title.grid(row=row, column=0, padx=15, pady=(10, 4), sticky="w")
        
        row += 1
        self.lang_optionmenu = CTK.CTkOptionMenu(master=sidebar_frame,
                                                  values=["中文", "English"],
                                                  command=self.change_language_event,
                                                  variable=self.lang_var,
                                                  width=180)
        self.lang_optionmenu.grid(row=row, column=0, padx=15, pady=(4, 10), sticky="w")
        
        # 分隔线
        row += 1
        separator2b = CTK.CTkFrame(master=sidebar_frame, height=2, fg_color=("#2CC985", "#1DB970"))
        separator2b.grid(row=row, column=0, padx=15, pady=5, sticky="ew")
        
        # ===== 外观设置 =====
        row += 1
        self.appearance_title = CTK.CTkLabel(master=sidebar_frame, text=self._('appearance_settings'),
                                       font=CTK.CTkFont(size=13, weight="bold"),
                                       anchor="w")
        self.appearance_title.grid(row=row, column=0, padx=15, pady=(10, 4), sticky="w")
        
        row += 1
        self.appearance_mode_label = CTK.CTkLabel(master=sidebar_frame, text=self._('theme_mode'), anchor="w", font=CTK.CTkFont(size=11))
        self.appearance_mode_label.grid(row=row, column=0, padx=15, pady=(4, 2), sticky="w")
        
        row += 1
        appearance_mode_optionemenu = CTK.CTkOptionMenu(master=sidebar_frame,
                                                        values=["Dark", "Light", "System"],
                                                        command=self.change_appearance_mode_event,
                                                        variable=self.theme_var,
                                                        width=180)
        appearance_mode_optionemenu.grid(row=row, column=0, padx=15, pady=(2, 6), sticky="w")
        
        row += 1
        self.scaling_label = CTK.CTkLabel(master=sidebar_frame, text=self._('ui_scale'), anchor="w", font=CTK.CTkFont(size=11))
        self.scaling_label.grid(row=row, column=0, padx=15, pady=(4, 2), sticky="w")
        
        row += 1
        scaling_optionemenu = CTK.CTkOptionMenu(master=sidebar_frame,
                                                values=["80%", "90%", "100%", "110%", "120%"],
                                                command=self.change_scaling_event,
                                                variable=self.scaling_var,
                                                width=180)
        scaling_optionemenu.grid(row=row, column=0, padx=15, pady=(2, 10), sticky="w")
        
        # 分隔线
        row += 1
        separator3 = CTK.CTkFrame(master=sidebar_frame, height=2, fg_color=("#2CC985", "#1DB970"))
        separator3.grid(row=row, column=0, padx=15, pady=5, sticky="ew")
        
        # ===== 模型设置 =====
        row += 1
        self.model_title = CTK.CTkLabel(master=sidebar_frame, text=self._('model_settings'),
                                    font=CTK.CTkFont(size=13, weight="bold"),
                                    anchor="w")
        self.model_title.grid(row=row, column=0, padx=15, pady=(10, 4), sticky="w")
        
        row += 1
        self.yolo_label = CTK.CTkLabel(master=sidebar_frame, text=self._('select_yolo_model'), anchor="w", font=CTK.CTkFont(size=11))
        self.yolo_label.grid(row=row, column=0, padx=15, pady=(4, 2), sticky="w")
        
        row += 1
        # 获取模型目录（兼容打包后的 exe）
        models_dir = os.path.join(get_base_path(), "models")
        yolo_files = [f for f in os.listdir(models_dir) if f.endswith('.pt')] if os.path.exists(models_dir) else []
        if not yolo_files:
            message = self._('no_model_warning')
            tk.messagebox.showwarning(self._('warning'), message)
            sys.exit()
        
        if self.yolo_model_var.get() not in yolo_files:
            self.yolo_model_var.set(yolo_files[0])
        yolo_model_menu = CTK.CTkOptionMenu(master=sidebar_frame, values=yolo_files, 
                                            variable=self.yolo_model_var, width=180)
        yolo_model_menu.grid(row=row, column=0, padx=15, pady=(4, 15), sticky="w")
        
        # 检查配置文件（兼容打包后的 exe）
        row += 1
        fpath_conf = os.path.join(get_base_path(), 'conf', 'config.ini')
        if os.path.exists(fpath_conf):
            config = common.get_config_info(os.path.abspath(fpath_conf))
            segany_path = config['Models']['seganymodel_path']
            self.fpath_segany = os.path.join(get_base_path(), os.path.relpath(segany_path))
            if not os.path.exists(self.fpath_segany):
                message = self._('missing_model_warning')
                tk.messagebox.showwarning(self._('warning'), message)
                sys.exit()
        else:
            message = self._('no_config_warning')
            tk.messagebox.showwarning(self._('warning'), message)
            sys.exit()

    def _clear_detection_log(self):
        """清空检测日志"""
        if self.detection_log_text:
            self.detection_log_text.configure(state="normal")
            self.detection_log_text.delete("1.0", "end")
            self.detection_log_text.insert("1.0", self._('waiting') + "\n")
            self.detection_log_text.configure(state="disabled")

    def _set_work_mode(self, mode):
        """设置工作模式（0=普通, 1=统计）"""
        self.work_mode_var.set(mode)
        self._update_work_mode_buttons()

    def _update_work_mode_buttons(self):
        """根据当前工作模式高亮对应按钮"""
        mode = self.work_mode_var.get()
        normal_btn = self.detection_vars.get('work_mode_normal_btn')
        stats_btn = self.detection_vars.get('work_mode_stats_btn')
        mode_hint = self.detection_vars.get('work_mode_hint')

        normal_color = CTK.ThemeManager.theme["CTkButton"]["fg_color"] if hasattr(CTK, 'ThemeManager') else ("#3B8ED0", "#1F6AA5")
        highlight_color = ("#2CC985", "#1A8F5C")

        if mode == 0:
            if normal_btn: normal_btn.configure(fg_color=highlight_color)
            if stats_btn: stats_btn.configure(fg_color=normal_color)
            if mode_hint: mode_hint.configure(text=self._('work_mode_normal_hint'))
        else:
            if normal_btn: normal_btn.configure(fg_color=normal_color)
            if stats_btn: stats_btn.configure(fg_color=highlight_color)
            if mode_hint: mode_hint.configure(text=self._('work_mode_statistics_hint'))

    def _append_detection_log(self, text, log_type="info"):
        """向检测日志框添加文本"""
        if self.detection_log_text:
            self.detection_log_text.configure(state="normal")
            prefix = ""
            if log_type == "success":
                prefix = "✓ "
            elif log_type == "error":
                prefix = "✗ "
            elif log_type == "warning":
                prefix = "⚠ "
            self.detection_log_text.insert("end", prefix + text + "\n")
            self.detection_log_text.see("end")
            self.detection_log_text.configure(state="disabled")

    def start_detection(self):
        if not self.yolo_model_var.get():
            messagebox.showwarning(self._('warning'), self._('select_model_first'))
            return

        input_dir = self.detection_vars['indir'].get().strip()
        if not input_dir:
            messagebox.showwarning(self._('warning'), self._('select_input_dir_first'))
            return

        # 输出目录固定为程序根目录下的 project；同名项目自动加时间后缀
        _, project_name, project_dir = project_web.unique_project_dir(
            get_base_path(), self.detection_vars['projid'].get())
        yolo_model_path = os.path.join(get_base_path(), "models", self.yolo_model_var.get())

        def _box_size(var, default):
            try:
                return max(0, int(float(var.get())))
            except (TypeError, ValueError):
                return default

        dct_var_detection = {
            'input_directory': input_dir,
            'output_directory': self.project_root,
            'project_id': project_name,
            'conf_thresh': self.confslid_var.get(),
            'overlap_thresh': self.overslid_var.get(),
            'suppress_thresh': self.suppressslid_var.get(),
            'show_candidates': self.show_candidates_var.get(),
            'slice_infer': self.slice_var.get(),
            'multi_scale': self.multiscale_var.get(),
            'tta': self.tta_var.get(),
            'shape_prior': self.shape_prior_var.get(),
            'min_box_size': _box_size(self.min_box_var, 20),
            'max_box_size': _box_size(self.max_box_var, 0),
            'add_overlay': self.add_overlay_var.get(),
            'yolo_model': yolo_model_path,
            'gpu': self.use_GPU.get(),
            'cpu': self.nb_wanted_cpu.get(),
            'work_mode': self.work_mode_var.get()}  # 0=普通, 1=统计

        self._clear_detection_log()
        self._append_detection_log(self._('preparing'))
        self._append_detection_log(self._('result_root_hint').format(project_dir))

        # 使用线程执行检测，避免 UI 冻结
        threading.Thread(target=self.run_detection_workflow,
                         args=(dct_var_detection, project_name, project_dir)).start()

    def run_detection_workflow(self, dct_var_detection, web_project_name, web_project_dir):
        """在子线程中运行检测工作流，完成后去重并登记到网页"""
        # 定义日志回调函数
        def log_callback(msg, log_type="info"):
            self._append_detection_log(msg, log_type)
            self.root.update_idletasks()

        # 定义进度回调函数
        def progress_callback(current, total):
            self._append_detection_log(self._('detecting').format(current, total))
            self.root.update_idletasks()

        execution_log = detection_workflow(dct_var_detection, gui=True,
                                           progress_callback=progress_callback,
                                           log_callback=log_callback)

        # ---- 统计模式 ----
        if isinstance(execution_log, dict) and execution_log.get('work_mode') == 'statistics':
            self._handle_statistics_mode(execution_log, dct_var_detection,
                                         web_project_name, web_project_dir)
            return

        # ---- 普通模式 ----
        if execution_log is None:
            self._append_detection_log(self._('detection_success'), "success")
            self._run_dedup_if_needed(dct_var_detection, web_project_name, web_project_dir)
        else:
            self._append_detection_log(self._('detection_error'), "error")

    def _run_dedup_if_needed(self, dct_var_detection, web_project_name, web_project_dir):
        """普通模式：按需去重，然后把最终结果登记到网页"""
        project_id = dct_var_detection['project_id']
        globinfo_path = os.path.join(web_project_dir, f"{project_id}_globinfo.csv")

        if self.dedup_var.get() == 1 and os.path.exists(globinfo_path):
            self._run_dedup_on_globinfo(globinfo_path, web_project_dir)

        self._register_detection_web_task(web_project_name, web_project_dir, project_id)

    def _register_detection_web_task(self, project_name, project_dir, project_id):
        """把普通检测结果写入 project 网页索引"""
        globinfo_path = os.path.join(project_dir, f"{project_id}_globinfo.csv")
        dedup_path = os.path.join(project_dir, f"{project_id}_globinfo_dedup.csv")
        source = dedup_path if os.path.exists(dedup_path) else globinfo_path
        summary_path = os.path.join(project_dir, f"{project_id}_summary.csv")
        dedup_summary = os.path.join(project_dir, f"{project_id}_summary_dedup.csv")
        summaries = [p for p in (dedup_summary, summary_path) if os.path.exists(p)]

        try:
            df = pd.read_csv(source)
            image_count = df['img_id'].nunique() if 'img_id' in df.columns else 0
            self._append_detection_log(
                f"网页登记来源: {os.path.basename(source)}，"
                f"{len(df)} 行 / {image_count} 张图片", "info")
        except Exception:
            pass

        try:
            index_path = project_web.register_detection_task(
                get_base_path(), project_name, [source], project_dir,
                summary_paths=summaries)
            self._append_detection_log(
                self._('web_index_saved').format(index_path), "success")
        except Exception as e:
            self._append_detection_log(f"结果页面生成失败: {str(e)}", "error")

    def _handle_statistics_mode(self, stats_info, dct_var_detection,
                                web_project_name, web_project_dir):
        """统计模式后期处理：逐子目录去重 + 生成统计表"""
        self._append_detection_log(self._('detection_success'), "success")
        project_dir = stats_info['project_dir']
        subdirs = stats_info['subdirs']

        # ---- 如果启用去重，对每个子目录分别去重 ----
        do_dedup = self.dedup_var.get() == 1
        if do_dedup:
            self._append_detection_log("")
            self._append_detection_log("══════ 开始逐子目录孢囊去重 ══════")
            self.root.update_idletasks()

        for sd in subdirs:
            sd['dedup_removed'] = 0  # 默认去重删除数为 0
            if do_dedup and sd['globinfo_path'] and os.path.exists(sd['globinfo_path']):
                sub_output = sd.get('sub_output_dir', '')
                if sub_output:
                    self._append_detection_log(f"  → 子目录去重: {sd['name']}")
                    self.root.update_idletasks()
                    try:
                        _, removed = self._run_dedup_on_globinfo(
                            sd['globinfo_path'], sub_output, silent=True)
                        sd['dedup_removed'] = removed
                    except Exception as e:
                        self._append_detection_log(
                            f"    子目录 '{sd['name']}' 去重出错: {str(e)}", "error")

        if do_dedup:
            self._append_detection_log("══════ 去重流程结束 ══════")

        # ---- 生成统计表 ----
        self._generate_statistics_csv(project_dir, dct_var_detection['project_id'], subdirs)

        # ---- 登记到网页 ----
        available = sum(1 for sd in subdirs
                        if sd.get('globinfo_path') and
                        os.path.exists(sd.get('globinfo_path', '')))
        self._append_detection_log(
            f"网页登记来源: {available}/{len(subdirs)} 个子目录有 globinfo", "info")
        try:
            index_path = project_web.register_statistics_task(
                get_base_path(), web_project_name, subdirs, web_project_dir)
            self._append_detection_log(
                self._('web_index_saved').format(index_path), "success")
        except Exception as e:
            self._append_detection_log(f"结果页面生成失败: {str(e)}", "error")

    def _run_dedup_on_globinfo(self, globinfo_path, output_dir, silent=False):
        """对单个 globinfo 文件执行去重，返回 (df_clean, removed_count)"""
        if not os.path.exists(globinfo_path):
            return None, 0

        if not silent:
            self._append_detection_log("")
            self._append_detection_log("══════ 开始跨图片孢囊去重 ══════")
            self.root.update_idletasks()

        def dedup_log(msg, log_type="info"):
            prefix_map = {"info": "  → ", "success": "  ✓ ",
                          "warning": "  ⚠ ", "error": "  ✗ "}
            self._append_detection_log(prefix_map.get(log_type, "  ") + msg, log_type)
            self.root.update_idletasks()

        def dedup_progress(current, total):
            if current % max(1, total // 10) == 0 or current == total:
                self._append_detection_log(f"  → 去重进度: {current}/{total} 图片对已比较")
                self.root.update_idletasks()

        try:
            df_clean, removed_count = run_deduplication(
                globinfo_path=globinfo_path,
                output_dir=output_dir,
                iou_threshold=0.3,
                area_threshold=0.5,
                log_callback=dedup_log,
                progress_callback=dedup_progress,
                adjacent_only=True
            )

            if not silent:
                self._append_detection_log("")
                self._append_detection_log(
                    f"去重完成: 共移除 {removed_count} 个重复检测目标", "success")
                self._append_detection_log(
                    f"去重后有效目标: {len(df_clean)} 个", "success")
                self._append_detection_log(
                    f"去重后 globinfo 已保存: *_globinfo_dedup.csv", "info")
                self._append_detection_log(
                    f"去重报告: deduplication_report.txt", "info")
                self._append_detection_log("══════ 去重流程结束 ══════")
            else:
                self._append_detection_log(
                    f"  ✓ {os.path.basename(os.path.dirname(globinfo_path))}: "
                    f"移除 {removed_count} 个重复", "success")

            return df_clean, removed_count

        except Exception as e:
            self._append_detection_log(f"去重过程出错: {str(e)}", "error")
            import traceback
            traceback.print_exc()
            return None, 0

    def _generate_statistics_csv(self, project_dir, project_id, subdirs):
        """生成统计模式汇总表 CSV"""
        csv_path = os.path.join(project_dir, f"{project_id}_subdir_stats.csv")
        rows = []
        for sd in subdirs:
            rows.append({
                '子文件夹名': sd['name'],
                '死孢囊数量': sd['dead'],
                '活孢囊数量': sd['live'],
                '去除重数量': sd.get('dedup_removed', 0)
            })

        df_stats = pd.DataFrame(rows)
        df_stats.to_csv(csv_path, index=False, encoding='utf-8-sig')

        total_live = df_stats['活孢囊数量'].sum()
        total_dead = df_stats['死孢囊数量'].sum()
        total_removed = df_stats['去除重数量'].sum()

        self._append_detection_log("")
        self._append_detection_log("══════ 统计模式汇总 ══════", "success")
        self._append_detection_log(
            f"子目录数: {len(subdirs)}  |  "
            f"活孢囊: {total_live}  |  死孢囊: {total_dead}  |  "
            f"去重删除: {total_removed}", "success")
        self._append_detection_log(
            f"统计表已保存: {csv_path}", "info")
        self._append_detection_log("════════════════════════", "success")

        # 输出每个子目录的明细
        for sd in subdirs:
            self._append_detection_log(
                f"  {sd['name']}: 活{sd['live']} 死{sd['dead']} 去重删{sd.get('dedup_removed', 0)}",
                "info")

    def tabview_callback(self, value=None):
        selected_tab = value if value is not None else self.tabview.get()
        if "目标检测" in selected_tab or "Detection" in selected_tab:
            self.set_detection_tab()
        elif "手动编辑" in selected_tab or "Manual Edit" in selected_tab:
            self.set_edition_tab()
        elif "修改再训练" in selected_tab or "Retrain Edit" in selected_tab:
            self.set_retrain_tab()
        elif "目标分割" in selected_tab or "Segmentation" in selected_tab:
            self.set_segmentation_tab()
        elif "检测结果" in selected_tab or "Results" in selected_tab:
            self.set_results_tab()
        elif "文档" in selected_tab or "Docs" in selected_tab:
            self.set_documentation_tab()

    def set_central_tabview(self):
        self.tabview = CTK.CTkTabview(master=self.root,
                                 command=self.tabview_callback,
                                 fg_color=("gray95", "gray15"),
                                 segmented_button_fg_color=("gray80", "gray25"),
                                 segmented_button_selected_color=("#2CC985", "#1DB970"),  # 明快绿色
                                 segmented_button_selected_hover_color=("#3DD99E", "#2ECC8F"),
                                 corner_radius=10)
        self.tabview.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.tabview.add(self._('tab_detection'))
        self.tabview.add(self._('tab_edition'))
        self.tabview.add(self._('tab_retrain'))
        self.tabview.add(self._('tab_segmentation'))
        self.tabview.add(self._('tab_results'))
        self.tabview.add(self._('tab_docs'))
        
        self.detection_tab = self.tabview.tab(self._('tab_detection'))
        self.edition_tab = self.tabview.tab(self._('tab_edition'))
        self.retrain_tab = self.tabview.tab(self._('tab_retrain'))
        self.segmentation_tab = self.tabview.tab(self._('tab_segmentation'))
        self.results_tab = self.tabview.tab(self._('tab_results'))
        self.documentation_tab = self.tabview.tab(self._('tab_docs'))

        if True:
            self.set_detection_tab()
            self.set_documentation_tab()

    def load_document_content(self, doc_type):
        """加载文档内容"""
        base_dir = get_base_path()
        doc_dir = os.path.join(base_dir, 'doc')
        
        doc_files = {
            'guide_cn': os.path.join(doc_dir, 'User_Guide_CN.md'),
            'guide_en': os.path.join(doc_dir, 'User_Guide_EN.md'),
            'readme': os.path.join(doc_dir, 'Readme.md'),  # 从 doc 目录读取
        }
        
        doc_path = doc_files.get(doc_type)
        if doc_path and os.path.exists(doc_path):
            try:
                with open(doc_path, 'r', encoding='utf-8') as f:
                    return f.read()
            except Exception as e:
                return f"无法加载文档: {str(e)}"
        else:
            return "文档文件不存在"
    
    def show_document_in_viewer(self, doc_type, title):
        """在文档查看器中显示文档内容"""
        content = self.load_document_content(doc_type)
        
        # 清除旧内容
        for widget in self.doc_content_frame.winfo_children():
            widget.destroy()
        
        # 创建滚动文本框
        text_frame = CTK.CTkFrame(master=self.doc_content_frame, fg_color=("white", "#2B2B2B"))
        text_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # 使用tkinter Text组件（支持滚动）
        text_widget = tk.Text(
            text_frame,
            wrap="word",
            font=("Microsoft YaHei", 11),  # 使用支持中文的字体
            bg=("#2B2B2B" if CTK.get_appearance_mode() == "Dark" else "white"),
            fg=("#E0E0E0" if CTK.get_appearance_mode() == "Dark" else "#333333"),
            insertbackground="white" if CTK.get_appearance_mode() == "Dark" else "black",
            relief="flat",
            padx=15,
            pady=15
        )
        
        # 添加滚动条
        scrollbar = CTK.CTkScrollbar(text_frame, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        scrollbar.pack(side="right", fill="y")
        text_widget.pack(side="left", fill="both", expand=True)
        
        # 插入文档内容
        text_widget.insert("1.0", content)
        text_widget.configure(state="disabled")  # 只读模式
        
        # 更新标题
        self.doc_viewer_title.configure(text=title)
    
    def set_documentation_tab(self):
        """设置文档标签页"""
        doc_tab = self.documentation_tab
        doc_tab.grid_columnconfigure(0, weight=0)
        doc_tab.grid_columnconfigure(1, weight=1)
        doc_tab.grid_rowconfigure(0, weight=1)
        
        # 左侧文档列表
        list_frame = CTK.CTkFrame(master=doc_tab, corner_radius=0, width=200)
        list_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 2))
        list_frame.grid_rowconfigure(10, weight=1)
        
        # 列表标题
        list_title = CTK.CTkLabel(master=list_frame, text=self._('doc_list'),
                                   font=CTK.CTkFont(size=16, weight="bold"),
                                   text_color=("#2CC985", "#2CC985"))
        list_title.grid(row=0, column=0, padx=15, pady=(20, 15))
        
        # 文档按钮
        btn_cn = CTK.CTkButton(master=list_frame, text=self._('guide_cn'),
                               command=lambda: self.show_document_in_viewer('guide_cn', '中文用户指南'),
                               height=40, corner_radius=8, fg_color=("#3A8ED0", "#2A7EB0"),
                               hover_color=("#4A9EE0", "#3A8EC0"), anchor="w")
        btn_cn.grid(row=1, column=0, padx=10, pady=5, sticky="ew")
        
        btn_en = CTK.CTkButton(master=list_frame, text=self._('guide_en'),
                               command=lambda: self.show_document_in_viewer('guide_en', 'English User Guide'),
                               height=40, corner_radius=8, fg_color=("#5A6E7D", "#4A5E6D"),
                               hover_color=("#6A7E8D", "#5A6E7D"), anchor="w")
        btn_en.grid(row=2, column=0, padx=10, pady=5, sticky="ew")
        
        btn_readme = CTK.CTkButton(master=list_frame, text=self._('readme'),
                                   command=lambda: self.show_document_in_viewer('readme', '项目说明 README'),
                                   height=40, corner_radius=8, fg_color=("#4A8A5A", "#3A7A4A"),
                                   hover_color=("#5A9A6A", "#4A8A5A"), anchor="w")
        btn_readme.grid(row=3, column=0, padx=10, pady=5, sticky="ew")
        
        # 右侧文档查看器
        viewer_frame = CTK.CTkFrame(master=doc_tab, corner_radius=10,
                                    fg_color=("gray95", "gray20"))
        viewer_frame.grid(row=0, column=1, sticky="nsew", padx=(2, 0))
        
        # 查看器标题
        self.doc_viewer_title = CTK.CTkLabel(master=viewer_frame, text=self._('select_doc_hint'),
                                             font=CTK.CTkFont(size=18, weight="bold"),
                                             text_color=("#2CC985", "#2CC985"))
        self.doc_viewer_title.pack(anchor="w", padx=20, pady=(15, 10))
        
        # 内容区域
        self.doc_content_frame = CTK.CTkFrame(master=viewer_frame, fg_color=("gray95", "gray20"))
        self.doc_content_frame.pack(fill="both", expand=True, padx=10, pady=(5, 10))
        
        # 初始化提示
        hint_label = CTK.CTkLabel(master=self.doc_content_frame, 
                                   text=self._('doc_hint'),
                                   font=CTK.CTkFont(size=14),
                                   text_color=("gray50", "gray50"))
        hint_label.place(relx=0.5, rely=0.5, anchor="center")

    def set_results_tab(self):
        """检测结果标签页 - 查看 globinfo 和 summary 数据"""
        # 清空现有内容
        for widget in self.results_tab.winfo_children():
            widget.destroy()
        
        # 主容器
        main_container = CTK.CTkFrame(master=self.results_tab, fg_color="transparent")
        main_container.pack(fill="both", expand=True, padx=15, pady=10)
        main_container.grid_columnconfigure(0, weight=1)
        
        # ===== 功能介绍 =====
        intro_card = CTK.CTkFrame(master=main_container, corner_radius=10,
                                 fg_color=("#E8F5E9", "#1A3D1A"))
        intro_card.grid(row=0, column=0, padx=10, pady=(0, 5), sticky="ew")
        
        intro_label = CTK.CTkLabel(
            master=intro_card,
            text=self._('results_intro'),
            font=CTK.CTkFont(size=11),
            anchor="w",
            justify="left"
        )
        intro_label.grid(row=0, column=0, padx=12, pady=8, sticky="w")
        
        # ===== 选择目录卡片 =====
        dir_card = self._create_card_frame(main_container, self._('select_result_dir'), 1, 0, pady=(0, 5))
        dir_card.grid_columnconfigure(1, weight=1)
        
        # 目录变量 (已在 __init__ 中初始化)
        # 恢复目录选择标签文本（如果之前有选择）
        current_dir = self.results_dir_var.get()
        dir_text = os.path.relpath(current_dir) if current_dir else self._('not_selected')
        
        select_dir_btn = CTK.CTkButton(master=dir_card, text=self._('select_dir'),
                                       command=self._select_results_dir,
                                       width=100)
        select_dir_btn.grid(row=2, column=0, padx=12, pady=(5, 5), sticky="w")
        
        results_dir_label = CTK.CTkLabel(master=dir_card, text=dir_text, anchor="w",
                                             text_color=("gray50", "gray60"), font=CTK.CTkFont(size=10))
        results_dir_label.grid(row=2, column=1, padx=(8, 12), pady=(5, 5), sticky="ew")
        self.results_dir_label = results_dir_label  # 保存引用以便后续更新
        
        load_btn = CTK.CTkButton(master=dir_card, text=self._('load_results'),
                                 command=self._load_results_data,
                                 width=120, height=35,
                                 font=CTK.CTkFont(size=14))
        load_btn.grid(row=3, column=0, columnspan=2, padx=12, pady=(5, 8), sticky="ew")
        
        # 验证集评估（真值来自「修改再训练」导出的 validation_gt.csv）
        eval_frame = CTK.CTkFrame(master=dir_card, fg_color="transparent")
        eval_frame.grid(row=4, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="ew")
        eval_frame.grid_columnconfigure(1, weight=1)
        gt_btn = CTK.CTkButton(master=eval_frame, text=self._('select_gt_file'), width=140,
                                command=self._select_eval_gt)
        gt_btn.grid(row=0, column=0, padx=(0, 6), sticky="w")
        run_btn = CTK.CTkButton(master=eval_frame, text=self._('eval_btn'), width=140,
                                command=self._run_evaluation)
        run_btn.grid(row=0, column=1, padx=(0, 6), sticky="w")
        self.eval_gt_label = CTK.CTkLabel(master=eval_frame, text=self._('not_selected'), anchor="w",
                                          text_color=("gray50", "gray60"),
                                          font=CTK.CTkFont(size=10), wraplength=320)
        self.eval_gt_label.grid(row=1, column=0, columnspan=2, pady=(3, 0), sticky="ew")
        
        # ===== 统计信息卡片 =====
        self.stats_card = self._create_card_frame(main_container, self._('statistics'), 2, 0, pady=(0, 5))
        self.stats_card.grid_columnconfigure((0, 1, 2, 3), weight=1)
        
        # 统计标签 (已在 __init__ 中初始化)
        stats_items = [
            ('total', self._('total_detections'), "0"),
            ('live', self._('live_cysts'), "0"),
            ('dead', self._('dead_cysts'), "0"),
            ('images', self._('images_processed'), "0"),
        ]
        
        for i, (key, label, default) in enumerate(stats_items):
            stat_label = CTK.CTkLabel(master=self.stats_card, text=label,
                                      font=CTK.CTkFont(size=11), anchor="w")
            stat_label.grid(row=2, column=i, padx=10, pady=(5, 0), sticky="w")
            
            value_label = CTK.CTkLabel(master=self.stats_card, text=default,
                                       font=CTK.CTkFont(size=20, weight="bold"),
                                       text_color=("#2CC985", "#2CC985"))
            value_label.grid(row=3, column=i, padx=10, pady=(0, 8), sticky="w")
            self.stats_labels[key] = value_label
        
        # ===== 详细结果卡片 =====
        self.results_data_card = self._create_card_frame(main_container, self._('globinfo_data'), 3, 0, pady=(0, 5))
        self.results_data_card.grid_columnconfigure(0, weight=1)
        self.results_data_card.grid_rowconfigure(2, weight=1)
        
        # 创建表格框架
        table_frame = CTK.CTkFrame(master=self.results_data_card, fg_color=("white", "#2B2B2B"))
        table_frame.grid(row=2, column=0, padx=10, pady=(5, 5), sticky="nsew")
        table_frame.pack_propagate(False)
        
        # 使用 Treeview 显示表格
        self.results_tree = ttk.Treeview(table_frame, show='headings', height=8)
        self.results_tree.pack(side="left", fill="both", expand=True)
        
        # 滚动条
        scrollbar_y = CTK.CTkScrollbar(table_frame, orientation="vertical", command=self.results_tree.yview)
        scrollbar_y.pack(side="right", fill="y")
        self.results_tree.configure(yscrollcommand=scrollbar_y.set)
        
        # 绑定双击事件打开图片
        self.results_tree.bind("<Double-Button-1>", self._on_results_tree_double_click)
        
        # ===== Summary 卡片 =====
        self.summary_data_card = self._create_card_frame(main_container, self._('summary_data'), 4, 0, pady=(0, 5))
        self.summary_data_card.grid_columnconfigure(0, weight=1)
        self.summary_data_card.grid_rowconfigure(2, weight=1)
        
        # 创建 Summary 表格框架
        summary_frame = CTK.CTkFrame(master=self.summary_data_card, fg_color=("white", "#2B2B2B"))
        summary_frame.grid(row=2, column=0, padx=10, pady=(5, 5), sticky="nsew")
        summary_frame.pack_propagate(False)
        
        self.summary_tree = ttk.Treeview(summary_frame, show='headings', height=5)
        self.summary_tree.pack(side="left", fill="both", expand=True)
        
        scrollbar_y2 = CTK.CTkScrollbar(summary_frame, orientation="vertical", command=self.summary_tree.yview)
        scrollbar_y2.pack(side="right", fill="y")
        self.summary_tree.configure(yscrollcommand=scrollbar_y2.set)
        
        # 绑定 summary 表格双击事件打开带标识图片
        self.summary_tree.bind("<Double-Button-1>", self._on_summary_tree_double_click)
    
    def _select_eval_gt(self):
        """选择验证集真值 CSV（由「修改再训练」导出的 validation_gt.csv）"""
        title = 'Select Validation GT' if self.lang_var.get() == 'English' else '选择验证集真值'
        fpath = filedialog.askopenfilename(initialdir='.', title=title,
                                           filetypes=[('CSV', '*.csv')])
        if fpath:
            self.eval_gt_var.set(fpath)
            if getattr(self, 'eval_gt_label', None) is not None:
                self.eval_gt_label.configure(text=fpath)

    def _run_evaluation(self):
        """用验证集真值评估当前检测结果，输出 Precision / Recall / F1 报告"""
        gt = self.eval_gt_var.get()
        result_dir = self.results_dir_var.get()
        if not gt or not os.path.exists(gt):
            messagebox.showwarning(self._('warning'), self._('eval_no_gt'))
            return
        if not result_dir or not os.path.isdir(result_dir):
            messagebox.showwarning(self._('warning'), self._('eval_no_results'))
            return
        globs = [f for f in os.listdir(result_dir) if f.endswith('_globinfo.csv')]
        if not globs:
            messagebox.showwarning(self._('warning'), self._('eval_no_results'))
            return
        try:
            from nemacounter.evaluation import evaluate_globinfo
            stats, report_path = evaluate_globinfo(
                os.path.join(result_dir, globs[0]), gt, out_dir=result_dir)
            en = self.lang_var.get() == 'English'
            msg = (f"Precision: {stats['precision'] * 100:.2f}%\n"
                   f"Recall:    {stats['recall'] * 100:.2f}%\n"
                   f"F1:        {stats['f1'] * 100:.2f}%\n"
                   f"TP={stats['tp']}  FP={stats['fp']}  FN={stats['fn']}\n\n"
                   + ('Report: ' if en else '报告: ') + report_path)
            messagebox.showinfo(self._('eval_title'), msg)
        except Exception as e:
            messagebox.showerror(self._('error'), str(e))

    def _select_results_dir(self):
        """选择检测结果目录"""
        title = 'Select Results Directory' if self.lang_var.get() == 'English' else '选择检测结果目录'
        dpath = filedialog.askdirectory(initialdir='.', title=title)
        if dpath:
            self.results_dir_var.set(dpath)
            self.results_dir_label.configure(text=os.path.relpath(dpath))
    
    def _load_results_data(self):
        """加载检测结果数据"""
        result_dir = self.results_dir_var.get()
        if not result_dir:
            messagebox.showwarning(self._('warning'), self._('select_dirs_first'))
            return
        
        try:
            # 查找 globinfo 文件
            globinfo_files = [f for f in os.listdir(result_dir) if f.endswith('_globinfo.csv')]
            summary_files = [f for f in os.listdir(result_dir) if f.endswith('_summary.csv')]
            
            if not globinfo_files:
                messagebox.showwarning(self._('warning'), f'在目录中未找到 *_globinfo.csv 文件:\n{result_dir}')
                return
            
            globinfo_path = os.path.join(result_dir, globinfo_files[0])
            summary_path = os.path.join(result_dir, summary_files[0]) if summary_files else None
            
            # 读取 globinfo
            df_glob = pd.read_csv(globinfo_path)
            
            # 保存数据框和目录路径供双击打开图片使用
            self._current_glob_df = df_glob
            self._current_result_dir = result_dir
            
            # 更新统计信息
            total = len(df_glob)
            live = int((df_glob['class'] == 0).sum()) if 'class' in df_glob.columns else 0
            dead = int((df_glob['class'] == 1).sum()) if 'class' in df_glob.columns else 0
            images = int(df_glob['img_id'].nunique()) if 'img_id' in df_glob.columns else 0
            
            self.stats_labels['total'].configure(text=str(total))
            self.stats_labels['live'].configure(text=str(live))
            self.stats_labels['dead'].configure(text=str(dead))
            self.stats_labels['images'].configure(text=str(images))
            
            # 清空并重新配置 globinfo 表格
            self.results_tree['columns'] = ()
            self.results_tree.delete(*self.results_tree.get_children())
            
            columns = list(df_glob.columns)
            self.results_tree['columns'] = columns
            self.results_tree['show'] = 'headings'
            
            # 记录 img_id 列的索引
            self._img_id_column_index = columns.index('img_id') if 'img_id' in columns else -1
            
            for i, col in enumerate(columns):
                self.results_tree.heading(col, text=col)
                # 最后一列使用 stretch=True 实现自适应缩放
                stretch = (i == len(columns) - 1)
                self.results_tree.column(col, width=100, anchor="w", stretch=stretch)
            
            # 插入数据
            for idx, row in df_glob.head(100).iterrows():
                self.results_tree.insert('', 'end', values=[str(v) for v in row.values])
            
            # 读取并更新 summary
            if summary_path and os.path.exists(summary_path):
                df_sum = pd.read_csv(summary_path)
                
                self.summary_tree['columns'] = ()
                self.summary_tree.delete(*self.summary_tree.get_children())
                
                sum_columns = list(df_sum.columns)
                self.summary_tree['columns'] = sum_columns
                self.summary_tree['show'] = 'headings'
                
                # 记录 summary 中 img_id 列的索引
                self._summary_img_id_column_index = sum_columns.index('img_id') if 'img_id' in sum_columns else -1
                
                for i, col in enumerate(sum_columns):
                    self.summary_tree.heading(col, text=col)
                    stretch = (i == len(sum_columns) - 1)
                    self.summary_tree.column(col, width=100, anchor="w", stretch=stretch)
                
                for idx, row in df_sum.iterrows():
                    self.summary_tree.insert('', 'end', values=[str(v) for v in row.values])
                
                self._append_results_log(f"成功加载 {globinfo_files[0]} 和 {summary_files[0]}", "success")
            else:
                self._append_results_log(f"成功加载 {globinfo_files[0]} (无 summary 文件)", "success")
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror(self._('error'), f"加载失败: {str(e)}")

    def _on_results_tree_double_click(self, event):
        """处理结果表格双击事件，打开对应图片"""
        # 获取点击的列
        region = self.results_tree.identify_region(event.x, event.y)
        if region != "cell":
            return
        
        column = self.results_tree.identify_column(event.x)
        # 获取列索引（#1, #2, ...）
        col_index = int(column.replace('#', '')) - 1
        
        # 检查是否点击的是 img_id 列
        if col_index != self._img_id_column_index:
            return
        
        # 获取双击的行
        item = self.results_tree.identify_row(event.y)
        if not item:
            return
        
        # 获取该行的 img_id 值
        values = self.results_tree.item(item, 'values')
        img_id = values[col_index] if col_index < len(values) else None
        
        if not img_id:
            return
        
        # 查找图片文件
        result_dir = self._current_result_dir
        img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
        
        # img_id 可能是完整路径或文件名
        img_path = None
        
        # 1. 如果 img_id 是完整路径且存在
        if os.path.exists(img_id):
            img_path = img_id
        else:
            # 2. 在结果目录中查找同名文件
            img_name = os.path.basename(img_id)
            for ext in img_extensions:
                potential_path = os.path.join(result_dir, img_name + ext)
                if os.path.exists(potential_path):
                    img_path = potential_path
                    break
                # 也尝试不添加扩展名的情况
                potential_path2 = os.path.join(result_dir, img_name)
                if os.path.exists(potential_path2):
                    img_path = potential_path2
                    break
            
            # 3. 在 img 子目录中查找
            if not img_path:
                img_subdir = os.path.join(result_dir, 'img')
                if os.path.exists(img_subdir):
                    for ext in img_extensions:
                        potential_path = os.path.join(img_subdir, img_name + ext)
                        if os.path.exists(potential_path):
                            img_path = potential_path
                            break
                        potential_path2 = os.path.join(img_subdir, img_name)
                        if os.path.exists(potential_path2):
                            img_path = potential_path2
                            break
        
        # 尝试打开图片
        if img_path and os.path.exists(img_path):
            try:
                if sys.platform == 'win32':
                    os.startfile(img_path)
                elif sys.platform == 'darwin':
                    subprocess.run(['open', img_path])
                else:
                    subprocess.run(['xdg-open', img_path])
            except Exception as e:
                messagebox.showerror(self._('error'), f"无法打开图片: {str(e)}")
        else:
            # 尝试使用 img_id 作为相对路径
            if not img_path:
                messagebox.showwarning(self._('warning'), f"找不到图片文件:\n{img_id}")

    def _on_summary_tree_double_click(self, event):
        """处理 summary 表格双击事件，打开带标识的图片（bounding_boxes 目录）"""
        # 获取点击的列
        region = self.summary_tree.identify_region(event.x, event.y)
        if region != "cell":
            return
        
        column = self.summary_tree.identify_column(event.x)
        # 获取列索引（#1, #2, ...）
        col_index = int(column.replace('#', '')) - 1
        
        # 检查是否点击的是 img_id 列
        if col_index != self._summary_img_id_column_index:
            return
        
        # 获取双击的行
        item = self.summary_tree.identify_row(event.y)
        if not item:
            return
        
        # 获取该行的 img_id 值
        values = self.summary_tree.item(item, 'values')
        img_id = values[col_index] if col_index < len(values) else None
        
        if not img_id:
            return
        
        # 查找带标识的图片（bounding_boxes 目录）
        result_dir = self._current_result_dir
        img_name = os.path.basename(img_id)
        img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
        
        # 优先在 img/bounding_boxes 目录查找
        img_path = None
        bb_subdir = os.path.join(result_dir, 'img', 'bounding_boxes')
        
        if os.path.exists(bb_subdir):
            for ext in img_extensions:
                potential_path = os.path.join(bb_subdir, img_name + ext)
                if os.path.exists(potential_path):
                    img_path = potential_path
                    break
                # 也尝试原始文件名
                potential_path2 = os.path.join(bb_subdir, img_name)
                if os.path.exists(potential_path2):
                    img_path = potential_path2
                    break
        
        # 如果找不到，在结果目录直接查找
        if not img_path:
            for ext in img_extensions:
                potential_path = os.path.join(result_dir, img_name + ext)
                if os.path.exists(potential_path):
                    img_path = potential_path
                    break
        
        # 尝试打开图片
        if img_path and os.path.exists(img_path):
            try:
                if sys.platform == 'win32':
                    os.startfile(img_path)
                elif sys.platform == 'darwin':
                    subprocess.run(['open', img_path])
                else:
                    subprocess.run(['xdg-open', img_path])
            except Exception as e:
                messagebox.showerror(self._('error'), f"无法打开图片: {str(e)}")
        else:
            messagebox.showwarning(self._('warning'), f"找不到带标识的图片:\n{img_name}\n\n请确认 bounding_boxes 目录存在且包含该图片")
    
    def _append_results_log(self, text, log_type="info"):
        """向结果日志添加文本"""
        # 检测结果页面没有单独的日志，直接 print 到控制台
        print(f"[{log_type.upper()}] {text}")

    def _create_card_frame(self, parent, title, row, column, padx=20, pady=10):
        """创建统一的卡片框架"""
        card = CTK.CTkFrame(master=parent, corner_radius=10,
                            border_width=1,
                            border_color=("#2CC985", "#1DB970"))  # 明快绿色边框
        card.grid(row=row, column=column, padx=padx, pady=pady, sticky="ew")
        
        title_label = CTK.CTkLabel(master=card, text=title,
                                    font=CTK.CTkFont(size=14, weight="bold"),
                                    anchor="w")
        title_label.grid(row=0, column=0, padx=15, pady=(12, 8), sticky="w")
        
        separator = CTK.CTkFrame(master=card, height=1, fg_color=("#2CC985", "#1DB970"))
        separator.grid(row=1, column=0, padx=15, pady=(0, 10), sticky="ew")

        card._title_label = title_label
        card._separator = separator
        card._base_title = title
        return card

    def _make_card_collapsible(self, card, collapsed, title_key, state_key):
        """让卡片标题可点击折叠；内容控件会保留原 grid 位置"""
        title_label = getattr(card, '_title_label', None)
        separator = getattr(card, '_separator', None)
        base_title = getattr(card, '_base_title', None) or self._(title_key)
        if title_label is None:
            return

        state = {'collapsed': bool(collapsed), 'grids': {}}
        grid_keys = ('row', 'column', 'columnspan', 'rowspan',
                     'padx', 'pady', 'ipadx', 'ipady', 'sticky')

        def apply():
            if state['collapsed']:
                for widget in card.winfo_children():
                    if widget in (title_label, separator):
                        continue
                    info = widget.grid_info()
                    if not info:
                        continue
                    state['grids'][widget] = {
                        k: info[k] for k in grid_keys if k in info
                    }
                    widget.grid_forget()
                title_label.configure(text=f"▶ {base_title}")
            else:
                for widget, info in state['grids'].items():
                    try:
                        widget.grid(**info)
                    except Exception:
                        pass
                state['grids'].clear()
                title_label.configure(text=f"▼ {base_title}")

        def toggle(_event=None):
            state['collapsed'] = not state['collapsed']
            setattr(self, state_key, state['collapsed'])
            apply()

        try:
            title_label.configure(cursor='hand2')
        except Exception:
            pass
        title_label.bind('<Button-1>', toggle)
        if separator is not None:
            separator.bind('<Button-1>', toggle)
        card._toggle_collapse = toggle
        apply()

    def _create_file_selector(self, parent, row, label_text, button_text, command, var, label_ref):
        """创建统一的文件选择器"""
        label = CTK.CTkLabel(master=parent, text=label_text, anchor="w")
        label.grid(row=row, column=0, padx=15, pady=(5, 5), sticky="w")
        
        button = CTK.CTkButton(master=parent, text=button_text,
                               command=command, width=100)
        button.grid(row=row+1, column=0, padx=15, pady=(0, 10), sticky="w")
        
        path_label = CTK.CTkLabel(master=parent, text="未选择", anchor="w",
                                  text_color=("gray50", "gray60"))
        path_label.grid(row=row+1, column=1, padx=(10, 15), pady=(0, 10), sticky="ew")
        
        return path_label

    def _create_slider_control(self, parent, row, col, label_text, default_value, command):
        """创建统一的滑块控件"""
        label = CTK.CTkLabel(master=parent, text=f"{label_text}: {default_value}", 
                              anchor="w", font=CTK.CTkFont(size=13))
        label.grid(row=row, column=col, padx=15, pady=(5, 0), sticky="ew")
        
        slider = CTK.CTkSlider(master=parent, from_=0, to=1,
                               number_of_steps=100, command=command)
        slider.set(default_value)
        slider.grid(row=row+1, column=col, padx=15, pady=(5, 10), sticky="ew")
        
        return label, slider

    def set_detection_tab(self):
        """目标检测标签页 - 统一的卡片式布局"""
        # 清空现有内容
        for widget in self.detection_tab.winfo_children():
            widget.destroy()
        
        # 主容器：上方可滚动区域 + 下方固定操作栏（保证开始检测按钮始终可见）
        host = CTK.CTkFrame(master=self.detection_tab, fg_color="transparent", corner_radius=0)
        host.pack(fill="both", expand=True, padx=20, pady=10)

        main_container = CTK.CTkScrollableFrame(master=host, fg_color="transparent",
                                               orientation="vertical")
        main_container.pack(fill="both", expand=True, padx=0, pady=0)
        main_container.grid_columnconfigure(0, weight=1)
        
        # ===== 功能介绍 =====
        intro_card = CTK.CTkFrame(master=main_container, corner_radius=10,
                                  fg_color=("#E8F5E9", "#1A3D1A"))
        intro_card.grid(row=0, column=0, padx=15, pady=(0, 5), sticky="ew")
        
        intro_label = CTK.CTkLabel(
            master=intro_card,
            text=self._('detection_intro'),
            font=CTK.CTkFont(size=11),
            anchor="w",
            justify="left"
        )
        intro_label.grid(row=0, column=0, padx=12, pady=8, sticky="w")
        
        # ===== 项目设置卡片 =====
        project_card = self._create_card_frame(main_container, self._('project_settings'), 1, 0)
        project_card.grid_columnconfigure(1, weight=1)
        
        project_label = CTK.CTkLabel(master=project_card, text=self._('project_name'), anchor="w")
        project_label.grid(row=2, column=0, padx=12, pady=(3, 3), sticky="w")
        
        projid_entry = CTK.CTkEntry(master=project_card, placeholder_text=self._('project_placeholder'),
                                    textvariable=self.projid_detection_var, width=280)
        projid_entry.grid(row=2, column=1, padx=12, pady=(3, 5), sticky="w")
        
        self.detection_vars['projid'] = projid_entry

        # 输入图像目录也放在项目设置卡片中
        indir_label = CTK.CTkLabel(master=project_card, text=self._('input_dir'), anchor="w")
        indir_label.grid(row=3, column=0, padx=12, pady=(3, 3), sticky="w")

        current_indir = self.detection_vars['indir'].get()
        indir_text = current_indir if current_indir else self._('not_selected')

        indir_button = CTK.CTkButton(
            master=project_card, text=self._('select_dir'), width=100,
            command=lambda: self.open_directory(
                self.detection_vars['indir'], self.detection_vars['indir_label']))
        indir_button.grid(row=4, column=0, padx=12, pady=(0, 5), sticky="w")

        indir_path_label = CTK.CTkLabel(master=project_card, text=indir_text, anchor="w",
                                       text_color=("gray50", "gray60"),
                                       font=CTK.CTkFont(size=10), wraplength=320)
        indir_path_label.grid(row=4, column=1, padx=(8, 12), pady=(0, 5), sticky="ew")
        self.detection_vars['indir_label'] = indir_path_label

        # 结果固定保存在 project 下，并提供网页入口
        open_page_btn = CTK.CTkButton(
            master=project_card, text=self._('open_results_page'), width=100,
            command=self.open_results_page)
        open_page_btn.grid(row=5, column=0, padx=12, pady=(0, 5), sticky="w")

        root_label = CTK.CTkLabel(
            master=project_card,
            text=self._('result_root_hint').format(self.project_root), anchor="w",
            text_color=("gray50", "gray60"), font=CTK.CTkFont(size=10), wraplength=320)
        root_label.grid(row=5, column=1, padx=(8, 12), pady=(0, 5), sticky="ew")

        # ===== 检测参数卡片 =====
        params_card = self._create_card_frame(main_container, self._('detection_params'), 2, 0)
        params_card.grid_columnconfigure((0, 1), weight=1)
        
        # 置信度阈值
        self.label_conf_slider, conf_slider = self._create_slider_control(
            params_card, 2, 0, self._('confidence_threshold'), self.confslid_var.get(), self.display_confidence)
        conf_slider.configure(variable=self.confslid_var)
        self.display_confidence(self.confslid_var.get())

        # 重叠度阈值
        self.label_overl_slider, overlap_slider = self._create_slider_control(
            params_card, 2, 1, self._('overlap_threshold'), self.overslid_var.get(), self.display_overlap)
        overlap_slider.configure(variable=self.overslid_var)
        self.display_overlap(self.overslid_var.get())
        
        # 保存选项
        overlay_switch = CTK.CTkSwitch(master=params_card, variable=self.add_overlay_var,
                                        onvalue=1, offvalue=0, text=self._('save_overlay'))
        overlay_switch.grid(row=4, column=0, columnspan=1, padx=12, pady=(5, 8), sticky="w")
        
        # 去重选项
        dedup_switch = CTK.CTkSwitch(master=params_card, variable=self.dedup_var,
                                      onvalue=1, offvalue=0, text=self._('dedup_cross_images'))
        dedup_switch.grid(row=4, column=1, columnspan=1, padx=12, pady=(5, 8), sticky="w")
        
        # ===== 高级精度选项 =====
        self.label_suppress_slider, suppress_slider = self._create_slider_control(
            params_card, 5, 0, self._('suppress_threshold'), self.suppressslid_var.get(), self.display_suppress)
        suppress_slider.configure(variable=self.suppressslid_var)
        self.display_suppress(self.suppressslid_var.get())

        cand_switch = CTK.CTkSwitch(master=params_card, variable=self.show_candidates_var,
                                    onvalue=1, offvalue=0, text=self._('show_candidates'))
        cand_switch.grid(row=5, column=1, padx=12, pady=(5, 2), sticky="w")

        slice_switch = CTK.CTkSwitch(master=params_card, variable=self.slice_var,
                                     onvalue=1, offvalue=0, text=self._('slice_infer'))
        slice_switch.grid(row=6, column=1, padx=12, pady=(2, 2), sticky="w")

        multi_switch = CTK.CTkSwitch(master=params_card, variable=self.multiscale_var,
                                     onvalue=1, offvalue=0, text=self._('multi_scale'))
        multi_switch.grid(row=7, column=0, padx=12, pady=(2, 2), sticky="w")

        tta_switch = CTK.CTkSwitch(master=params_card, variable=self.tta_var,
                                   onvalue=1, offvalue=0, text=self._('tta_switch'))
        tta_switch.grid(row=7, column=1, padx=12, pady=(2, 2), sticky="w")

        prior_switch = CTK.CTkSwitch(master=params_card, variable=self.shape_prior_var,
                                     onvalue=1, offvalue=0, text=self._('shape_prior'))
        prior_switch.grid(row=8, column=0, columnspan=2, padx=12, pady=(2, 8), sticky="w")

        # ===== 检测框边长过滤 =====
        size_frame = CTK.CTkFrame(master=params_card, fg_color="transparent")
        size_frame.grid(row=9, column=0, columnspan=2, padx=12, pady=(0, 2), sticky="ew")
        size_frame.grid_columnconfigure((1, 3), weight=1)

        min_label = CTK.CTkLabel(master=size_frame, text=self._('min_box_size'),
                                font=CTK.CTkFont(size=11), anchor="w")
        min_label.grid(row=0, column=0, padx=(0, 4), sticky="w")
        min_entry = CTK.CTkEntry(master=size_frame, textvariable=self.min_box_var, width=70)
        min_entry.grid(row=0, column=1, padx=(0, 10), sticky="w")
        max_label = CTK.CTkLabel(master=size_frame, text=self._('max_box_size'),
                                font=CTK.CTkFont(size=11), anchor="w")
        max_label.grid(row=0, column=2, padx=(0, 4), sticky="w")
        max_entry = CTK.CTkEntry(master=size_frame, textvariable=self.max_box_var, width=70)
        max_entry.grid(row=0, column=3, sticky="w")
        CTK.CTkLabel(master=params_card, text=self._('box_size_hint'), anchor="w",
                     text_color=("gray50", "gray60"),
                     font=CTK.CTkFont(size=10)).grid(
                         row=10, column=0, columnspan=2, padx=12, pady=(0, 4), sticky="w")

        # 检测参数手动保存：默认灰色禁用，改动后才可点击
        save_settings_btn = CTK.CTkButton(
            master=params_card, text=self._('save_settings'), width=180, height=32,
            command=self._save_detection_settings, state='disabled')
        save_settings_btn.grid(row=11, column=0, columnspan=2, padx=12,
                               pady=(0, 8), sticky="e")
        self._save_settings_button = save_settings_btn
        self.detection_vars['save_settings_button'] = save_settings_btn
        self._bind_detection_setting_traces()
        self._update_save_settings_button_state()

        # ===== 参数悬停说明（按鼠标位置命中，标签与控件均有效）=====
        reset_tooltips()
        for w, key in (
            (self.label_conf_slider, 'conf'), (conf_slider, 'conf'),
            (self.label_overl_slider, 'overlap'), (overlap_slider, 'overlap'),
            (self.label_suppress_slider, 'suppress'), (suppress_slider, 'suppress'),
            (overlay_switch, 'overlay'), (dedup_switch, 'dedup'),
            (cand_switch, 'candidates'), (slice_switch, 'slice'),
            (multi_switch, 'multiscale'), (tta_switch, 'tta'),
            (prior_switch, 'shape_prior'),
            (min_label, 'min_box'), (min_entry, 'min_box'),
            (max_label, 'max_box'), (max_entry, 'max_box'),
        ):
            register_tooltip(w, key, self)
        
        # ===== 工作模式卡片 =====
        mode_card = self._create_card_frame(main_container, self._('work_mode_label'), 3, 0)
        mode_card.grid_columnconfigure((0, 1), weight=1)
        
        # 普通模式按钮
        normal_btn = CTK.CTkButton(
            master=mode_card,
            text=self._('work_mode_normal'),
            width=140, height=36,
            corner_radius=8,
            command=lambda: self._set_work_mode(0)
        )
        normal_btn.grid(row=1, column=0, padx=12, pady=(5, 8), sticky="ew")
        
        # 统计模式按钮
        stats_btn = CTK.CTkButton(
            master=mode_card,
            text=self._('work_mode_statistics'),
            width=140, height=36,
            corner_radius=8,
            command=lambda: self._set_work_mode(1)
        )
        stats_btn.grid(row=1, column=1, padx=12, pady=(5, 8), sticky="ew")
        
        # 模式提示
        mode_hint = CTK.CTkLabel(
            master=mode_card,
            text=self._('work_mode_normal_hint'),
            font=CTK.CTkFont(size=10),
            text_color=("gray50", "gray60"),
            anchor="w"
        )
        mode_hint.grid(row=2, column=0, columnspan=2, padx=12, pady=(0, 5), sticky="w")
        
        # 保存按钮引用用于高亮切换
        self.detection_vars['work_mode_normal_btn'] = normal_btn
        self.detection_vars['work_mode_stats_btn'] = stats_btn
        self.detection_vars['work_mode_hint'] = mode_hint
        
        # 初始高亮
        self._update_work_mode_buttons()

        # 检测参数与工作模式默认折叠，点击标题展开
        self._make_card_collapsible(
            params_card, self._detection_params_collapsed,
            'detection_params', '_detection_params_collapsed')
        self._make_card_collapsible(
            mode_card, self._work_mode_collapsed,
            'work_mode_label', '_work_mode_collapsed')

        # ===== 日志显示卡片 =====
        log_card = self._create_card_frame(main_container, self._('progress'), 4, 0)
        log_card.grid_columnconfigure(0, weight=1)
        
        # 创建日志文本框
        self.detection_log_text = CTK.CTkTextbox(master=log_card, height=120, wrap="word",
                                                  font=CTK.CTkFont(size=11))
        self.detection_log_text.grid(row=2, column=0, padx=10, pady=(5, 5), sticky="ew")
        self.detection_log_text.insert("1.0", self._('waiting') + "\n")
        self.detection_log_text.configure(state="disabled")
        
        # 清空日志按钮
        clear_log_btn = CTK.CTkButton(master=log_card, text="清空日志", width=80, height=26,
                                       command=self._clear_detection_log)
        clear_log_btn.grid(row=3, column=0, padx=10, pady=(0, 5), sticky="e")
        
        # ===== 开始按钮（固定底部操作栏，始终可见，不随滚动消失）=====
        footer = CTK.CTkFrame(master=host, fg_color="transparent")
        footer.pack(fill="x", side="bottom", padx=0, pady=(8, 0))
        footer.grid_columnconfigure(0, weight=1)

        start_button = CTK.CTkButton(master=footer, text=self._('start_detection'),
                                      command=self.start_detection,
                                      width=280, height=45,
                                      font=CTK.CTkFont(size=16, weight="bold"),
                                      corner_radius=8)
        start_button.grid(row=0, column=0, padx=15, pady=10, sticky="ew")

    def set_edition_tab(self):
        """手动编辑标签页 - 统一的卡片式布局"""
        # 清空现有内容
        for widget in self.edition_tab.winfo_children():
            widget.destroy()
        
        # 主容器：上方可滚动区域 + 下方固定操作栏（保证开始按钮始终可见）
        host = CTK.CTkFrame(master=self.edition_tab, fg_color="transparent", corner_radius=0)
        host.pack(fill="both", expand=True, padx=15, pady=10)

        main_container = CTK.CTkScrollableFrame(master=host, fg_color="transparent",
                                               orientation="vertical")
        main_container.pack(fill="both", expand=True, padx=0, pady=0)
        main_container.grid_columnconfigure(0, weight=1)
        
        # ===== 功能介绍 =====
        intro_card = CTK.CTkFrame(master=main_container, corner_radius=10,
                                 fg_color=("#E3F2FD", "#1A2D3D"))
        intro_card.grid(row=0, column=0, padx=10, pady=(0, 5), sticky="ew")
        
        intro_label = CTK.CTkLabel(
            master=intro_card,
            text=self._('edition_intro'),
            font=CTK.CTkFont(size=11),
            anchor="w",
            justify="left"
        )
        intro_label.grid(row=0, column=0, padx=12, pady=8, sticky="w")
        
        # ===== 项目设置卡片 =====
        project_card = self._create_card_frame(main_container, self._('project_settings'), 1, 0, pady=(0, 5))
        project_card.grid_columnconfigure(1, weight=1)
        
        project_label = CTK.CTkLabel(master=project_card, text=self._('project_name'), anchor="w")
        project_label.grid(row=2, column=0, padx=12, pady=(3, 3), sticky="w")
        
        projid_entry = CTK.CTkEntry(master=project_card, placeholder_text=self._('project_placeholder'),
                                    textvariable=self.edition_vars['projid'], width=280)
        projid_entry.grid(row=2, column=1, padx=12, pady=(3, 5), sticky="w")
        
        # ===== 输入输出卡片 =====
        io_card = self._create_card_frame(main_container, self._('io_settings'), 2, 0, pady=(0, 5))
        io_card.grid_columnconfigure(1, weight=1)
        
        # 输入文件
        infile_label = CTK.CTkLabel(master=io_card, text=self._('globinfo_file'), anchor="w")
        infile_label.grid(row=2, column=0, padx=12, pady=(3, 3), sticky="w")
        
        infile_button = CTK.CTkButton(master=io_card, text=self._('select_file'),
                                       command=lambda: self.get_globinfo_fpath(self.edition_vars['infile'], infile_path_label),
                                       width=100)
        infile_button.grid(row=3, column=0, padx=12, pady=(0, 5), sticky="w")
        
        # 恢复之前的文件选择（如果有）
        current_infile = self.edition_vars['infile'].get()
        infile_text = os.path.relpath(current_infile) if current_infile else self._('not_selected')
        infile_path_label = CTK.CTkLabel(master=io_card, text=infile_text, anchor="w",
                                         text_color=("gray50", "gray60"), font=CTK.CTkFont(size=10))
        infile_path_label.grid(row=3, column=1, padx=(8, 12), pady=(0, 5), sticky="ew")
        self.edition_vars['infile_label'] = infile_path_label
        
        # 输出目录
        outdir_label = CTK.CTkLabel(master=io_card, text=self._('output_dir'), anchor="w")
        outdir_label.grid(row=4, column=0, padx=12, pady=(3, 3), sticky="w")
        
        outdir_button = CTK.CTkButton(master=io_card, text=self._('select_dir'),
                                      command=lambda: self.open_directory(self.edition_vars['outdir'], outdir_path_label),
                                      width=100)
        outdir_button.grid(row=5, column=0, padx=12, pady=(0, 5), sticky="w")
        
        # 恢复之前的目录选择（如果有）
        current_outdir = self.edition_vars['outdir'].get()
        outdir_text = os.path.relpath(current_outdir) if current_outdir else self._('not_selected')
        outdir_path_label = CTK.CTkLabel(master=io_card, text=outdir_text, anchor="w",
                                         text_color=("gray50", "gray60"), font=CTK.CTkFont(size=10))
        outdir_path_label.grid(row=5, column=1, padx=(8, 12), pady=(0, 5), sticky="ew")
        self.edition_vars['outdir_label'] = outdir_path_label
        
        # ===== 操作说明卡片 =====
        help_card = self._create_card_frame(main_container, self._('operation_instructions'), 3, 0, pady=(0, 5))
        help_card.grid_columnconfigure(0, weight=1)
        
        instructions = [
            self._('op_draw_box'),
            self._('op_delete_box'),
            self._('op_save'),
            self._('op_cancel')
        ]
        
        for i, text in enumerate(instructions):
            label = CTK.CTkLabel(master=help_card, text=text, anchor="w",
                                 font=CTK.CTkFont(size=11))
            label.grid(row=2+i, column=0, padx=12, pady=(2, 2), sticky="w")
        
        # ===== 日志显示卡片 =====
        log_card = self._create_card_frame(main_container, self._('progress'), 4, 0, pady=(0, 5))
        log_card.grid_columnconfigure(0, weight=1)
        
        # 创建日志文本框
        self.edition_log_text = CTK.CTkTextbox(master=log_card, height=60, wrap="word",
                                               font=CTK.CTkFont(size=11))
        self.edition_log_text.grid(row=2, column=0, padx=10, pady=(3, 3), sticky="ew")
        self.edition_log_text.insert("1.0", self._('waiting') + "\n")
        self.edition_log_text.configure(state="disabled")
        
        # 清空日志按钮
        clear_log_btn = CTK.CTkButton(master=log_card, text="清空日志", width=80, height=26,
                                       command=self._clear_edition_log)
        clear_log_btn.grid(row=3, column=0, padx=10, pady=(0, 3), sticky="e")
        
        # ===== 开始按钮（固定底部操作栏，始终可见，不随滚动消失）=====
        footer = CTK.CTkFrame(master=host, fg_color="transparent")
        footer.pack(fill="x", side="bottom", padx=0, pady=(8, 0))
        footer.grid_columnconfigure(0, weight=1)

        start_button = CTK.CTkButton(master=footer, text=self._('start_edition'),
                                     command=lambda: self.start_manual_edition(self.edition_vars['projid'],
                                                                                self.edition_vars['infile'],
                                                                                self.edition_vars['outdir']),
                                     width=280, height=45,
                                     font=CTK.CTkFont(size=16, weight="bold"),
                                     corner_radius=8)
        start_button.grid(row=0, column=0, padx=15, pady=10, sticky="ew")

    def _clear_edition_log(self):
        """清空编辑日志"""
        if self.edition_log_text:
            self.edition_log_text.configure(state="normal")
            self.edition_log_text.delete("1.0", "end")
            self.edition_log_text.insert("1.0", self._('waiting') + "\n")
            self.edition_log_text.configure(state="disabled")

    def _append_edition_log(self, text, log_type="info"):
        """向编辑日志框添加文本"""
        if self.edition_log_text:
            self.edition_log_text.configure(state="normal")
            prefix = ""
            if log_type == "success":
                prefix = "✓ "
            elif log_type == "error":
                prefix = "✗ "
            elif log_type == "warning":
                prefix = "⚠ "
            self.edition_log_text.insert("end", prefix + text + "\n")
            self.edition_log_text.see("end")
            self.edition_log_text.configure(state="disabled")

    def start_manual_edition(self, projid_entry, infile_var, outdir_var):
        fpath_globinfo = infile_var.get()
        dpath_parent = outdir_var.get()
        project_id = projid_entry.get()
        dpath_outdir = os.path.join(dpath_parent, project_id)

        if os.path.exists(fpath_globinfo) and dpath_outdir:
            if not os.path.exists(dpath_outdir):
                os.makedirs(dpath_outdir)
            try:
                # 清空并重置日志
                self._clear_edition_log()
                self._append_edition_log(self._('preparing'))
                
                # 定义进度回调函数
                def progress_callback(current, total):
                    self._append_edition_log(self._('processing').format(current, total))
                    self.root.update_idletasks()
                
                edition_workflow(fpath_globinfo, dpath_outdir, project_id, progress_callback=progress_callback)
                
                # 完成
                self._append_edition_log(self._('edition_complete'), "success")
            except Exception as e:
                self._append_edition_log(str(e), "error")
                messagebox.showerror(self._('error'), str(e))
        else:
            if not os.path.exists(fpath_globinfo):
                messagebox.showerror(self._('error'), self._('provide_globinfo'))
            if not dpath_outdir:
                messagebox.showerror(self._('error'), self._('provide_output_dir'))

    def set_retrain_tab(self):
        """修改再训练标签页 - 统一的卡片式布局（可滚动）"""
        # 清空现有内容
        for widget in self.retrain_tab.winfo_children():
            widget.destroy()
        
        # 主容器：上方可滚动区域 + 下方固定操作栏（保证开始按钮始终可见）
        host = CTK.CTkFrame(master=self.retrain_tab, fg_color="transparent", corner_radius=0)
        host.pack(fill="both", expand=True, padx=15, pady=10)

        main_container = CTK.CTkScrollableFrame(master=host, fg_color="transparent",
                                               orientation="vertical")
        main_container.pack(fill="both", expand=True, padx=0, pady=0)
        main_container.grid_columnconfigure(0, weight=1)
        
        # ===== 功能介绍 =====
        intro_card = CTK.CTkFrame(master=main_container, corner_radius=10,
                                 fg_color=("#FFF3E0", "#3D2D1A"))
        intro_card.grid(row=0, column=0, padx=10, pady=(0, 5), sticky="ew")
        
        intro_label = CTK.CTkLabel(
            master=intro_card,
            text=self._('retrain_intro'),
            font=CTK.CTkFont(size=11),
            anchor="w",
            justify="left"
        )
        intro_label.grid(row=0, column=0, padx=12, pady=8, sticky="w")

        # ===== 历史标注记录 =====
        history_card = self._create_card_frame(main_container, self._('retrain_history_title'), 1, 0, pady=(0, 5))
        history_card.grid_columnconfigure(0, weight=1)
        self.retrain_history_frame = CTK.CTkScrollableFrame(
            master=history_card, height=120, fg_color="transparent")
        self.retrain_history_frame.grid(row=2, column=0, padx=10, pady=(0, 8), sticky="ew")
        self._refresh_retrain_history()

        # ===== 项目设置卡片 =====
        project_card = self._create_card_frame(main_container, self._('project_settings'), 2, 0, pady=(0, 5))
        project_card.grid_columnconfigure(1, weight=1)
        
        project_label = CTK.CTkLabel(master=project_card, text=self._('project_name'), anchor="w")
        project_label.grid(row=2, column=0, padx=12, pady=(3, 3), sticky="w")
        
        projid_entry = CTK.CTkEntry(master=project_card, placeholder_text=self._('project_placeholder'),
                                    textvariable=self.retrain_vars['projid'], width=280)
        projid_entry.grid(row=2, column=1, padx=12, pady=(3, 5), sticky="w")

        open_page_btn = CTK.CTkButton(
            master=project_card, text=self._('open_results_page'), width=100,
            command=self.open_results_page)
        open_page_btn.grid(row=3, column=0, padx=12, pady=(0, 5), sticky="w")

        root_label = CTK.CTkLabel(
            master=project_card,
            text=self._('result_root_hint').format(self.project_root), anchor="w",
            text_color=("gray50", "gray60"), font=CTK.CTkFont(size=10), wraplength=320)
        root_label.grid(row=3, column=1, padx=(8, 12), pady=(0, 5), sticky="ew")

        # ===== 输入输出卡片 =====
        io_card = self._create_card_frame(main_container, self._('io_settings'), 3, 0, pady=(0, 5))
        io_card.grid_columnconfigure(1, weight=1)
        
        # 输入文件
        infile_label = CTK.CTkLabel(master=io_card, text=self._('globinfo_file'), anchor="w")
        infile_label.grid(row=2, column=0, padx=12, pady=(3, 3), sticky="w")
        
        infile_button = CTK.CTkButton(master=io_card, text=self._('select_file'),
                                       command=lambda: self.get_globinfo_fpath(self.retrain_vars['infile'], infile_path_label),
                                       width=100)
        infile_button.grid(row=3, column=0, padx=12, pady=(0, 5), sticky="w")
        
        current_infile = self.retrain_vars['infile'].get()
        infile_text = current_infile if current_infile and os.path.exists(current_infile) else self._('not_selected')
        infile_path_label = CTK.CTkLabel(master=io_card, text=infile_text, anchor="w",
                                         text_color=("gray50", "gray60"), font=CTK.CTkFont(size=10),
                                         wraplength=320)
        infile_path_label.grid(row=3, column=1, padx=(8, 12), pady=(0, 5), sticky="ew")
        self.retrain_vars['infile_label'] = infile_path_label

        # ===== 操作说明卡片 =====
        help_card = self._create_card_frame(main_container, self._('retrain_op_title'), 4, 0, pady=(0, 5))
        help_card.grid_columnconfigure(0, weight=1)
        
        instructions = [
            self._('retrain_op_draw'),
            self._('retrain_op_delete'),
            self._('retrain_op_class0'),
            self._('retrain_op_class1'),
            self._('retrain_op_save'),
            self._('retrain_op_skip'),
            self._('retrain_op_quit'),
        ]
        
        for i, text in enumerate(instructions):
            label = CTK.CTkLabel(master=help_card, text=text, anchor="w",
                                 font=CTK.CTkFont(size=11))
            label.grid(row=2+i, column=0, padx=12, pady=(2, 2), sticky="w")
        
        # ===== 日志显示卡片 =====
        log_card = self._create_card_frame(main_container, self._('progress'), 5, 0, pady=(0, 5))
        log_card.grid_columnconfigure(0, weight=1)
        
        self.retrain_log_text = CTK.CTkTextbox(master=log_card, height=60, wrap="word",
                                               font=CTK.CTkFont(size=11))
        self.retrain_log_text.grid(row=2, column=0, padx=10, pady=(3, 3), sticky="ew")
        self.retrain_log_text.insert("1.0", self._('waiting') + "\n")
        self.retrain_log_text.configure(state="disabled")
        
        clear_log_btn = CTK.CTkButton(master=log_card, text="清空日志", width=80, height=26,
                                       command=self._clear_retrain_log)
        clear_log_btn.grid(row=3, column=0, padx=10, pady=(0, 3), sticky="e")
        
        # ===== 开始按钮（固定底部操作栏，始终可见，不随滚动消失）=====
        footer = CTK.CTkFrame(master=host, fg_color="transparent")
        footer.pack(fill="x", side="bottom", padx=0, pady=(8, 0))
        footer.grid_columnconfigure(0, weight=1)

        start_button = CTK.CTkButton(master=footer, text=self._('start_retrain'),
                                     command=lambda: self.start_retrain_workflow(self.retrain_vars['projid'],
                                                                                  self.retrain_vars['infile']),
                                     width=280, height=45,
                                     font=CTK.CTkFont(size=16, weight="bold"),
                                     corner_radius=8)
        start_button.grid(row=0, column=0, padx=15, pady=(10, 5), sticky="ew")

        build_ds_button = CTK.CTkButton(master=footer,
                                        text=self._('build_dataset_from_boxes'),
                                        command=self.build_dataset_from_boxed_images,
                                        width=280, height=38,
                                        font=CTK.CTkFont(size=13),
                                        fg_color=("#3D9970", "#2E7D5B"),
                                        hover_color=("#2E7D5B", "#236047"),
                                        corner_radius=8)
        build_ds_button.grid(row=1, column=0, padx=15, pady=(0, 10), sticky="ew")

    def build_dataset_from_boxed_images(self):
        """从画框图片反向生成 YOLO 训练数据集（绿=活, 红=死）"""
        folder = filedialog.askdirectory(initialdir='.',
                                         title=self._('build_dataset_select_dir'))
        if not folder:
            return
        try:
            self._clear_retrain_log()
            self._append_retrain_log(self._('build_dataset_hint'))

            def progress_callback(current, total):
                self._append_retrain_log(self._('retrain_processing').format(current, total))
                self.root.update_idletasks()

            def log_callback(msg, log_type="info"):
                self._append_retrain_log(msg, log_type)
                self.root.update_idletasks()

            success, stats, msg = build_dataset_from_folder(
                folder, progress_callback=progress_callback, log_callback=log_callback)

            if success:
                summary = self._('build_dataset_done').format(
                    folder, stats.get('ok_images', 0), stats.get('class_0', 0),
                    stats.get('class_1', 0), stats.get('train_images', 0),
                    stats.get('val_images', 0))
                self._append_retrain_log(summary, "success")
                messagebox.showinfo(self._('success'), summary)
            else:
                text = msg if msg else self._('build_dataset_no_images')
                self._append_retrain_log(text, "error")
                messagebox.showerror(self._('error'), text)
        except Exception as e:
            self._append_retrain_log(str(e), "error")
            messagebox.showerror(self._('error'), str(e))

    def _refresh_retrain_history(self):
        """刷新修改再训练的历史会话列表"""
        frame = getattr(self, 'retrain_history_frame', None)
        if frame is None:
            return
        for widget in frame.winfo_children():
            widget.destroy()

        sessions = list_retrain_sessions()
        if not sessions:
            CTK.CTkLabel(master=frame, text=self._('retrain_history_empty'),
                         font=CTK.CTkFont(size=10), anchor="w", justify="left") \
                .pack(fill="x", padx=6, pady=6)
            return

        for session in sessions:
            row = CTK.CTkFrame(master=frame, corner_radius=6,
                               fg_color=("#F5F5F5", "#2B2B2B"))
            row.pack(fill="x", padx=4, pady=2)

            name = os.path.basename(session.get('input_file', ''))
            info = self._('retrain_history_item').format(
                name,
                session.get('project_id', ''),
                session.get('done', 0),
                session.get('total', 0),
                session.get('updated_at', ''))
            load_btn = CTK.CTkButton(
                master=row, text=f"{self._('retrain_history_load')}  {info}",
                height=26, command=lambda item=session: self._load_retrain_session(item))
            load_btn.pack(side="left", fill="x", expand=True, padx=(4, 2), pady=3)

            open_btn = CTK.CTkButton(
                master=row, text=self._('retrain_history_open_dir'), width=100, height=24,
                command=lambda item=session: self._open_retrain_dir(
                    item.get('output_dir', ''), item.get('project_id', '')))
            open_btn.pack(side="right", padx=(2, 4), pady=3)

    def _load_retrain_session(self, session):
        """点击历史记录：回填 globinfo 和项目名；输出目录固定为 project"""
        input_file = session.get('input_file', '')
        project_id = session.get('project_id', '')

        if input_file and os.path.exists(input_file):
            self.retrain_vars['infile'].set(input_file)
            label = self.retrain_vars.get('infile_label')
            if label is not None:
                label.configure(text=input_file)
        if project_id:
            self.retrain_vars['projid'].set(project_id)

        self._append_retrain_log(
            self._('retrain_history_loaded').format(
                os.path.basename(input_file),
                session.get('done', 0),
                session.get('total', 0)), "success")

    def _open_retrain_dir(self, path, project_id=''):
        """打开历史记录对应的输出目录（固定 root 时定位到具体项目目录）"""
        if not path:
            return
        target = path if os.path.isdir(path) else os.path.dirname(path)
        try:
            if (project_id and os.path.normcase(os.path.abspath(target)) ==
                    os.path.normcase(os.path.abspath(self.project_root))):
                candidate = os.path.join(self.project_root, project_id)
                if os.path.isdir(candidate):
                    target = candidate
        except Exception:
            pass
        if not os.path.isdir(target):
            messagebox.showwarning(self._('error'), self._('provide_output_dir'))
            return
        try:
            if hasattr(os, 'startfile'):
                os.startfile(target)
            else:
                webbrowser.open(target)
        except Exception as e:
            self._append_retrain_log(str(e), "error")

    def _clear_retrain_log(self):
        """清空再训练日志"""
        if hasattr(self, 'retrain_log_text') and self.retrain_log_text:
            self.retrain_log_text.configure(state="normal")
            self.retrain_log_text.delete("1.0", "end")
            self.retrain_log_text.insert("1.0", self._('waiting') + "\n")
            self.retrain_log_text.configure(state="disabled")

    def _append_retrain_log(self, text, log_type="info"):
        """向再训练日志框添加文本"""
        if hasattr(self, 'retrain_log_text') and self.retrain_log_text:
            self.retrain_log_text.configure(state="normal")
            prefix = ""
            if log_type == "success":
                prefix = "✓ "
            elif log_type == "error":
                prefix = "✗ "
            elif log_type == "warning":
                prefix = "⚠ "
            self.retrain_log_text.insert("end", prefix + text + "\n")
            self.retrain_log_text.see("end")
            self.retrain_log_text.configure(state="disabled")

    def _show_retrain_score_popup(self, gs, fallback_path=""):
        """再训练完成后弹出简易评分结果页：错误数 / 总数 / 正确率"""
        error_count = gs.get('score_error_count', 0)
        true_total = gs.get('score_true_total', 0)
        accuracy = gs.get('score_accuracy', 'N/A')
        sheet_path = gs.get('score_sheet_path') or fallback_path

        win = CTK.CTkToplevel(self.root)
        self._set_window_icon(win)
        win.title(self._('score_title'))
        win.resizable(False, False)
        win.transient(self.root)
        for col in range(3):
            win.grid_columnconfigure(col, weight=1)

        title = CTK.CTkLabel(master=win, text=self._('score_title'),
                             font=CTK.CTkFont(size=20, weight="bold"))
        title.grid(row=0, column=0, columnspan=3, padx=20, pady=(22, 14))

        items = [
            (self._('score_error'), str(error_count)),
            (self._('score_total'), str(true_total)),
            (self._('score_accuracy'), str(accuracy)),
        ]
        for col, (name, value) in enumerate(items):
            card = CTK.CTkFrame(master=win, corner_radius=10)
            card.grid(row=1, column=col, padx=10, pady=6, sticky="nsew")
            CTK.CTkLabel(master=card, text=name,
                         font=CTK.CTkFont(size=14)).pack(padx=16, pady=(14, 2))
            CTK.CTkLabel(master=card, text=value,
                         font=CTK.CTkFont(size=30, weight="bold")).pack(padx=16, pady=(2, 16))

        note = self._('score_detail_note').format(sheet_path)
        note_label = CTK.CTkLabel(master=win, text=note, wraplength=520, justify="left",
                                  text_color=("gray40", "gray70"),
                                  font=CTK.CTkFont(size=11))
        note_label.grid(row=2, column=0, columnspan=3, padx=20, pady=(14, 6), sticky="w")

        close_btn = CTK.CTkButton(master=win, text=self._('score_close'), width=120,
                                  command=win.destroy)
        close_btn.grid(row=3, column=0, columnspan=3, pady=(6, 20))

        # 居中显示在主窗口上方（尺寸由内容自适应，避免长路径被截断）
        win.update_idletasks()
        w = max(win.winfo_width(), 560)
        h = max(win.winfo_height(), 300)
        try:
            x = self.root.winfo_x() + (self.root.winfo_width() - w) // 2
            y = self.root.winfo_y() + (self.root.winfo_height() - h) // 2
            win.geometry(f"+{max(x, 0)}+{max(y, 0)}")
            win.grab_set()
        except Exception:
            pass
        win.lift()

    def start_retrain_workflow(self, projid_var, infile_var):
        fpath_globinfo = infile_var.get()
        if not os.path.exists(fpath_globinfo):
            messagebox.showerror(self._('error'), self._('provide_globinfo'))
            return

        # 再训练输出同样固定到 project，并使用唯一项目目录避免覆盖旧任务
        _, project_name, dataset_dir = project_web.unique_project_dir(
            get_base_path(), projid_var.get())

        try:
            self._clear_retrain_log()
            self._append_retrain_log(self._('preparing'))
            self._append_retrain_log(self._('result_root_hint').format(dataset_dir))

            def progress_callback(current, total):
                self._append_retrain_log(self._('retrain_processing').format(current, total))
                self.root.update_idletasks()

            def log_callback(msg, log_type="info"):
                self._append_retrain_log(msg, log_type)
                self.root.update_idletasks()

            success, annotated_data, global_stats = retrain_workflow(
                fpath_globinfo, self.project_root, project_name,
                progress_callback=progress_callback,
                log_callback=log_callback
            )
            self._refresh_retrain_history()

            if success:
                self._append_retrain_log(self._('retrain_complete'), "success")
                # 显示详细统计摘要
                self._display_retrain_stats(global_stats, annotated_data,
                                            self.project_root, project_name)
                # 直接弹出简易评分结果页
                fallback = os.path.abspath(os.path.join(
                    dataset_dir, "accuracy_score_sheet.txt"))
                self._show_retrain_score_popup(global_stats, fallback)
                # 登记到结果网页
                try:
                    index_path = project_web.register_retrain_task(
                        get_base_path(), project_name, annotated_data,
                        global_stats, dataset_dir)
                    self._append_retrain_log(
                        self._('web_index_saved').format(index_path), "success")
                except Exception as e:
                    self._append_retrain_log(f"结果页面生成失败: {str(e)}", "error")
            else:
                self._append_retrain_log("再训练流程失败，请检查日志。", "error")
        except Exception as e:
            self._append_retrain_log(str(e), "error")
            messagebox.showerror(self._('error'), str(e))

    def _display_retrain_stats(self, gs, annotated_data, dpath_parent, project_id):
        """在日志框显示批次识别统计摘要"""
        self._append_retrain_log("─" * 40)
        self._append_retrain_log(self._('retrain_stats_title'), "info")
        self._append_retrain_log("─" * 40)

        # 图片统计
        total = gs.get('total_images', 0)
        annotated = gs.get('annotated_images', 0)
        skipped = gs.get('skipped_images', 0)
        elapsed = gs.get('elapsed_formatted', '未记录')

        self._append_retrain_log("")
        self._append_retrain_log("【" + self._('retrain_stats_images') + "】", "info")
        self._append_retrain_log(self._('retrain_stats_total').format(total))
        self._append_retrain_log(self._('retrain_stats_annotated').format(annotated))
        if skipped > 0:
            self._append_retrain_log(self._('retrain_stats_skipped').format(skipped), "warning")
        self._append_retrain_log(self._('retrain_stats_time').format(elapsed))

        # 识别结果校正汇总
        orig_total = gs.get('orig_total_boxes', 0)
        orig_live = gs.get('orig_live', 0)
        orig_dead = gs.get('orig_dead', 0)
        final_total = gs.get('final_total_boxes', 0)
        final_live = gs.get('final_live', 0)
        final_dead = gs.get('final_dead', 0)

        self._append_retrain_log("")
        self._append_retrain_log("【" + self._('retrain_stats_summary') + "】", "info")
        self._append_retrain_log(self._('retrain_stats_orig').format(orig_total, orig_live, orig_dead))
        self._append_retrain_log(self._('retrain_stats_final').format(final_total, final_live, final_dead))

        # 错选率/漏选率
        del_total = gs.get('deleted_boxes', 0)
        del_live = gs.get('deleted_live', 0)
        del_dead = gs.get('deleted_dead', 0)
        add_total = gs.get('added_boxes', 0)
        add_live = gs.get('added_live', 0)
        add_dead = gs.get('added_dead', 0)
        chg_total = gs.get('class_corrected', 0)
        chg_0to1 = gs.get('class_0_to_1', 0)
        chg_1to0 = gs.get('class_1_to_0', 0)

        fp_rate = f"{del_total / orig_total * 100:.1f}%" if orig_total > 0 else "N/A"
        fn_rate = f"{add_total / final_total * 100:.1f}%" if final_total > 0 else "N/A"

        self._append_retrain_log("")
        self._append_retrain_log("【" + self._('retrain_stats_fp') + "】", "warning")
        self._append_retrain_log(self._('retrain_stats_fp_detail').format(del_total, del_live, del_dead, fp_rate))

        self._append_retrain_log("")
        self._append_retrain_log("【" + self._('retrain_stats_fn') + "】", "warning")
        self._append_retrain_log(self._('retrain_stats_fn_detail').format(add_total, add_live, add_dead, fn_rate))

        if chg_total > 0:
            self._append_retrain_log("")
            self._append_retrain_log("【" + self._('retrain_stats_class') + "】", "info")
            self._append_retrain_log(self._('retrain_stats_class_detail').format(chg_total, chg_0to1, chg_1to0))

        # 报告保存位置
        report_path = os.path.join(dpath_parent, project_id, "batch_detection_report.txt")
        self._append_retrain_log("")
        self._append_retrain_log(self._('retrain_report_saved').format(report_path), "success")
        self._append_retrain_log("─" * 40)

    def set_segmentation_tab(self):
        """目标分割标签页 - 统一的卡片式布局"""
        # 清空现有内容
        for widget in self.segmentation_tab.winfo_children():
            widget.destroy()
        
        # 主容器：上方可滚动区域 + 下方固定操作栏（保证开始按钮始终可见）
        host = CTK.CTkFrame(master=self.segmentation_tab, fg_color="transparent", corner_radius=0)
        host.pack(fill="both", expand=True, padx=30, pady=20)

        main_container = CTK.CTkScrollableFrame(master=host, fg_color="transparent",
                                               orientation="vertical")
        main_container.pack(fill="both", expand=True, padx=0, pady=0)
        main_container.grid_columnconfigure(0, weight=1)
        
        # ===== 功能介绍 =====
        intro_card = CTK.CTkFrame(master=main_container, corner_radius=10,
                                  fg_color=("#FFF3E0", "#3D2D1A"))
        intro_card.grid(row=0, column=0, padx=20, pady=(0, 10), sticky="ew")
        
        intro_label = CTK.CTkLabel(
            master=intro_card,
            text=self._('segmentation_intro'),
            font=CTK.CTkFont(size=12),
            anchor="w",
            justify="left"
        )
        intro_label.grid(row=0, column=0, padx=15, pady=12, sticky="w")
        
        # ===== 输入设置卡片 =====
        input_card = self._create_card_frame(main_container, self._('input_settings'), 1, 0)
        input_card.grid_columnconfigure(1, weight=1)
        
        infile_label = CTK.CTkLabel(master=input_card, text=self._('globinfo_file'), anchor="w")
        infile_label.grid(row=2, column=0, padx=15, pady=(5, 5), sticky="w")
        
        infile_var = CTK.StringVar()
        infile_button = CTK.CTkButton(master=input_card, text=self._('select_file'),
                                       command=lambda: self.get_globinfo_fpath(infile_var, infile_path_label),
                                       width=120)
        infile_button.grid(row=3, column=0, padx=15, pady=(0, 10), sticky="w")
        
        infile_path_label = CTK.CTkLabel(master=input_card, text=self._('not_selected'), anchor="w",
                                         text_color=("gray50", "gray60"), font=CTK.CTkFont(size=11))
        infile_path_label.grid(row=3, column=1, padx=(10, 15), pady=(0, 10), sticky="ew")
        
        self.segmentation_vars['infile'] = infile_var
        self.segmentation_vars['infile_label'] = infile_path_label
        
        # ===== 输出设置卡片 =====
        output_card = self._create_card_frame(main_container, self._('output_settings'), 2, 0)
        output_card.grid_columnconfigure(0, weight=1)
        
        add_overlay_var = self.seg_overlay_var
        self.segmentation_vars['add_overlay'] = add_overlay_var
        
        overlay_switch = CTK.CTkSwitch(master=output_card, variable=add_overlay_var,
                                        onvalue=1, offvalue=0, text=self._('save_mask_overlay'))
        overlay_switch.grid(row=2, column=0, padx=15, pady=(10, 10), sticky="w")
        
        # ===== 日志显示卡片 =====
        log_card = self._create_card_frame(main_container, self._('progress'), 3, 0)
        log_card.grid_columnconfigure(0, weight=1)
        
        # 创建日志文本框
        self.segmentation_log_text = CTK.CTkTextbox(master=log_card, height=80, wrap="word",
                                                     font=CTK.CTkFont(size=11))
        self.segmentation_log_text.grid(row=2, column=0, padx=10, pady=(5, 5), sticky="ew")
        self.segmentation_log_text.insert("1.0", self._('waiting') + "\n")
        self.segmentation_log_text.configure(state="disabled")
        
        # 清空日志按钮
        clear_log_btn = CTK.CTkButton(master=log_card, text="清空日志", width=80, height=28,
                                       command=self._clear_segmentation_log)
        clear_log_btn.grid(row=3, column=0, padx=10, pady=(0, 8), sticky="e")
        
        # ===== 开始按钮（固定底部操作栏，始终可见，不随滚动消失）=====
        footer = CTK.CTkFrame(master=host, fg_color="transparent")
        footer.pack(fill="x", side="bottom", padx=0, pady=(8, 0))
        footer.grid_columnconfigure(0, weight=1)

        start_button = CTK.CTkButton(master=footer, text=self._('start_segmentation'),
                                      command=lambda: self.start_segmentation(infile_var, add_overlay_var),
                                      width=280, height=45,
                                      font=CTK.CTkFont(size=16, weight="bold"),
                                      corner_radius=8)
        start_button.grid(row=0, column=0, padx=15, pady=10, sticky="ew")

    def start_segmentation(self, infile_var, add_overlay_var):
        """开始分割处理"""
        input_file = infile_var.get()
        if input_file == '':
            message = self._('no_globinfo_selected')
            messagebox.showwarning(self._('warning'), message)
        else:
            self._clear_segmentation_log()
            self._append_segmentation_log(self._('preparing'))
            threading.Thread(target=self.run_segmentation_workflow, args=({
                'input_file': input_file,
                'add_overlay': add_overlay_var.get(),
                'segany': self.fpath_segany,
                'gpu': self.use_GPU.get(),
                'cpu': self.nb_wanted_cpu.get()
            },)).start()

    def _clear_segmentation_log(self):
        """清空分割日志"""
        if self.segmentation_log_text:
            self.segmentation_log_text.configure(state="normal")
            self.segmentation_log_text.delete("1.0", "end")
            self.segmentation_log_text.insert("1.0", self._('waiting') + "\n")
            self.segmentation_log_text.configure(state="disabled")

    def _append_segmentation_log(self, text, log_type="info"):
        """向分割日志框添加文本"""
        if self.segmentation_log_text:
            self.segmentation_log_text.configure(state="normal")
            prefix = ""
            if log_type == "success":
                prefix = "✓ "
            elif log_type == "error":
                prefix = "✗ "
            elif log_type == "warning":
                prefix = "⚠ "
            self.segmentation_log_text.insert("end", prefix + text + "\n")
            self.segmentation_log_text.see("end")
            self.segmentation_log_text.configure(state="disabled")

    def run_segmentation_workflow(self, dct_var_segmentation):
        dct_var_segmentation['project_id'] = os.path.basename(dct_var_segmentation['input_file']).replace('_globinfo.csv', '')
        dct_var_segmentation['input_dir'] = os.path.dirname(dct_var_segmentation['input_file'])

        gpu_if_avail = utils.get_bool(dct_var_segmentation['gpu'])
        add_overlay = utils.get_bool(dct_var_segmentation['add_overlay'])
        utils.set_cpu_usage(dct_var_segmentation['cpu'])
        device = torch.device('cuda:0' if torch.cuda.is_available() and gpu_if_avail else 'cpu')

        if add_overlay:
            dpath_overlay = os.path.join(dct_var_segmentation['input_dir'], dct_var_segmentation['project_id'], 'img', 'segmentation')
            os.makedirs(dpath_overlay, exist_ok=True)

        if utils.check_file_existence(dct_var_segmentation['input_file']):
            df = pd.read_csv(dct_var_segmentation['input_file'])
            lst_img_paths = df['img_id'].unique()
            segmentation_model = PCNCounterSegmentation(dct_var_segmentation['segany'], device=device)
            df['surface'] = np.nan

            total_lines = len(df)
            completed_lines = 0

            for img_path in lst_img_paths:
                img = common.read_image(img_path)
                img_df = df[df['img_id'] == img_path]
                boxes = common.create_boxes(img_df)
                masks = segmentation_model.objects_segmentation(img, boxes)
                df.loc[df['img_id'] == img_path, 'surface'] = np.sum(np.sum(masks, axis=1), axis=1)

                if add_overlay:
                    add_masks_on_image(masks, img)
                    fpath_out_img = os.path.join(dpath_overlay, f"{dct_var_segmentation['project_id']}_{os.path.basename(img_path)}")
                    common.imwrite_unicode(fpath_out_img, img)

                    multicolored_img = create_multicolored_masks_image(masks)
                    fpath_out_multi = os.path.join(dpath_overlay,
                                                   f"{dct_var_segmentation['project_id']}_{os.path.basename(img_path)}_colored.png")
                    common.imwrite_unicode(fpath_out_multi, multicolored_img)

                completed_lines += len(img_df)
                progress = completed_lines / total_lines
                self._append_segmentation_log(f"Processing: {completed_lines}/{total_lines}")

            df.to_csv(dct_var_segmentation['input_file'], index=False)

            summary_fpath = os.path.join(dct_var_segmentation['input_dir'], f"{dct_var_segmentation['project_id']}_summary.csv")
            df_summary_original = pd.read_csv(summary_fpath)
            df_summary_new = common.create_summary_table(df, dct_var_segmentation['project_id'])
            df_summary = pd.merge(df_summary_original, df_summary_new[['img_id', 'surface_mean', 'surface_std']],
                                  on='img_id')
            df_summary.to_csv(summary_fpath, index=False)

            self._append_segmentation_log(self._('segmentation_complete'), "success")

    def update_progress(self, progress):
        """保留此方法以兼容现有代码，但不再使用"""
        pass


if __name__ == "__main__":
    app = PCNCounterGUI()
