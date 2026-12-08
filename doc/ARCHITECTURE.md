# PCNCounter 架构与模块说明

本文档面向开发者，说明代码分层、模块职责、关键数据流和扩展点。面向操作人员的使用说明请参见 [中文用户指南](User_Guide_CN.md)。

---

## 1. 总体架构

```
┌─────────────────────────────────────────────────────────────┐
│                     GUI 层 (Nemacounter_gui.py)              │
│  主窗口 / 侧边栏设置 / 标签页(检测·编辑·再训练·分割·结果·文档) │
└──────────────────────────┬──────────────────────────────────┘
                           │ 回调：progress_callback / log_callback
┌──────────────────────────▼──────────────────────────────────┐
│                      业务层 (nemacounter/)                   │
│  detection │ edition │ retrain │ segmentation │ deduplication│
│  evaluation │ overlay_labels │ project_web                   │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                      工具层 (nemacounter/)                   │
│  common (I/O·汇总表) │ utils (枚举·CPU) │ argsparsers (CLI)   │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│              外部依赖：YOLOv5 · SAM · OpenCV · pandas        │
└─────────────────────────────────────────────────────────────┘
```

**设计原则**

- GUI 只负责交互与展示，不直接实现检测/训练算法；所有耗时操作下沉到 `nemacounter` 模块，并通过回调把进度和日志回传给界面。
- 所有流程统一使用 `get_base_path()` / `resource_path()` 定位资源，兼容源码运行和 PyInstaller 打包后的 `_internal` 目录。
- 检测结果统一落在程序根目录下的 `project/`，由 `project_web.py` 负责生成可浏览的 HTML 汇总。

---

## 2. 模块职责

| 模块 | 主要职责 | 关键入口 |
|------|----------|----------|
| `Nemacounter_gui.py` | 主窗口、标签页、设置持久化、按钮回调 | `PCNCounterGUI`、`load_gui_settings()`、`save_gui_settings()`、`resource_path()` |
| `nemacounter/detection.py` | YOLOv5 推理、后处理（NMS/桥接框抑制/尺寸过滤/形状先验）、结果落盘 | `detection_workflow()`、`PCNCounterDetection`、`suppress_overlapping_cysts()` |
| `nemacounter/deduplication.py` | SIFT + 单应矩阵对齐跨视野图像，去重重复孢囊 | `run_deduplication()`、`compute_homography()` |
| `nemacounter/edition.py` | OpenCV 交互式画框编辑、校正结果导出 | `edition_workflow()`、`run_manual_annotation()` |
| `nemacounter/retrain.py` | 再训练标注、断点续标、YOLO 数据集导出、批次报告与准确率评分 | `retrain_workflow()`、`export_yolo_dataset()`、`register_retrain_session()` |
| `nemacounter/segmentation.py` | 加载 SAM 并对检出目标生成掩膜 | `PCNCounterSegmentation`、`segmentation_workflow()` |
| `nemacounter/evaluation.py` | 按面积分桶计算检测准确率 | `evaluate_globinfo()` |
| `nemacounter/overlay_labels.py` | 从带颜色画框的图片反推 YOLO 标签并划分数据集 | `build_dataset_from_folder()`、`extract_boxes_from_image()` |
| `nemacounter/project_web.py` | 任务索引、详情页、标注预览图、favicon 生成与旧数据修复 | `register_detection_task()`、`open_index()`、`_repair_empty_tasks()` |
| `nemacounter/common.py` | 中文路径安全的图像读写、`globinfo` / `summary` 汇总表构建 | `imread_unicode()`、`create_summary_table()` |
| `nemacounter/utils.py` | 图片枚举、CPU 限制等通用工具 | `list_image_files()`、`set_cpu_usage()` |
| `nemacounter/argsparsers.py` | 三个命令行入口的参数定义 | `detection_argument_parser()` 等 |
| `build.py` | 图标规范化与 PyInstaller 打包 | `ensure_app_icon()`、`build_exe()` |

---

## 3. 关键数据流

### 3.1 检测流程

```
图像目录
  → detection_workflow()
    → PCNCounterDetection 加载 YOLOv5 模型
    → 逐图推理 → 后处理（重叠抑制 / 桥接框 / 尺寸 / 形状先验）
    → 每图写入 *_globinfo.csv，汇总写入 *_summary.csv
    → 可选：绘制 bounding_boxes 可视化图
  → register_detection_task()
    → 读取 globinfo（缺失时从 summary 兜底）
    → 生成 web/annotations 预览图
    → 更新 web/tasks.json，重排 index.html 与详情页
```

工作模式：普通检测、统计模式（多子目录合并）、去重后统计。统计模式优先读取 `_dedup.csv`。

### 3.2 再训练流程

```
检测结果 / 标注目录
  → retrain_workflow()
    → annotate_single_image() 逐图人工校正
    → 进度写入 %APPDATA%/PCNCounter（支持断点续标）
    → export_yolo_dataset() 输出 YOLO 格式数据集
    → _generate_batch_report() / generate_accuracy_score_sheet() 生成报告
  → register_retrain_task() 写入项目汇总网页
```

### 3.3 项目汇总网页

`project_web.py` 生成静态页面，不依赖 Web 服务器：

- `project/index.html`：任务列表，显示项目名、时间、任务类型、图片数、活/死孢囊数。
- `project/web/tasks.json`：任务索引（唯一数据源）。
- `project/web/task_<id>.html`：任务详情，逐图列出检测框并链接到标注预览图。
- `project/web/favicon.png`：由 `conf/` 下的图标资源生成。

两个健壮性机制：

- `_repair_empty_tasks()`：打开汇总页时识别旧记录中重复的 `project/project` 路径，重新从实际结果目录生成条目。
- `_render_detail()` 使用 `os.path.relpath()` 按详情页所在目录计算预览图链接，避免出现 `web/web/annotations`。

---

## 4. 文件与数据约定

### 4.1 结果目录

```
project/
├── index.html
├── web/{tasks.json, favicon.png, task_*.html, annotations/}
└── <项目名>/
    ├── <项目名>_globinfo.csv
    ├── <项目名>_globinfo_dedup.csv
    ├── <项目名>_summary.csv
    └── img/bounding_boxes/
```

### 4.2 CSV 列

`globinfo.csv`：`img_id, xmin, ymin, xmax, ymax, class, confidence`

其中 `class` 为 `0`（活孢囊）/ `1`（死孢囊）。

`summary.csv`：按 `img_id` 汇总，包含 `detection_count`、`class_0_count`、`class_1_count`、`confidence_mean` 等列。

### 4.3 路径解析

- `get_base_path()`：源码运行时返回仓库根目录；打包后返回 exe 所在目录。
- `resource_path(relative_path)`：自动适配 `conf/` 等资源在 `_internal/` 中的位置。
- `project_root(base_path)`：返回 `<base_path>/project`，所有汇总数据集中于此。

---

## 5. 扩展点

| 想做的事 | 推荐位置 |
|----------|----------|
| 更换检测模型或新增类别 | `conf/config.ini`、`detection.py` 中类别映射 |
| 增加后处理规则 | `detection.py` 的 `suppress_*` / `filter_boxes_by_size` / `apply_shape_prior` |
| 改进去重算法 | `deduplication.py` 的 `compute_homography()` 与 `run_deduplication()` |
| 新增汇总页面字段 | `project_web.py` 的 `_render_index()` / `_render_detail()` 与 `build_entries_*` |
| 增加 GUI 标签页 | `Nemacounter_gui.py` 的 `PCNCounterGUI` 标签页构建方法 |
| 支持新图像格式 | `nemacounter/utils.py` 的 `list_image_files()` |

---

## 6. 已知限制

- SAM 模型权重约 2.4GB，不随仓库分发；需按 README 自行下载。
- 模型权重的许可条款由各自发布方决定，本仓库许可证不覆盖权重文件。
- 项目汇总页是纯静态 HTML，任务量大时 `tasks.json` 会线性增长；当前面向实验室批量规模设计。
