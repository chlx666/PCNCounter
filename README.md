# PCNCounter — 马铃薯孢囊线虫智能检测与分析系统

> PCNCounter（Potato Cyst Nematode Counter）是一款面向马铃薯孢囊线虫（PCN）实验室检测场景的桌面工具，集成 YOLOv5 自动检测、人工校正、跨图片去重、SAM 精细分割、模型再训练与项目结果汇总，用于替代显微镜下人工计数的低效流程。

![PCNCounter 图标](conf/Snipaste_2026-05-19_11-08-20.jpg)

[English Guide](doc/User_Guide_EN.md) · [简体中文用户指南](doc/User_Guide_CN.md) · [详细设计说明书](doc/PCNCounter_设计说明书.md) · [架构与模块说明](doc/ARCHITECTURE.md) · [开发指南](doc/DEVELOPMENT.md)

---

## 功能特性

| 模块 | 说明 |
|------|------|
| 目标检测 | 使用 YOLOv5 批量检测显微镜图像中的孢囊，区分活孢囊 / 死孢囊，输出 `*_globinfo.csv` 与 `*_summary.csv` |
| 手动编辑 | 对检测结果进行人工校正、增删框，并可将校正结果导出为 YOLOv5 训练格式 |
| 跨图片去重 | 对相邻视野重复出现的孢囊进行空间位置匹配去重，生成 `_dedup.csv` |
| 目标分割 | 基于 Segment Anything（SAM）对检出目标做精细分割 |
| 修改再训练 | 从标注数据构建数据集、划分训练/验证集，支持模型再训练与准确率评分 |
| 项目汇总网页 | 每次任务自动写入 `project/index.html`，按项目展示图片数、活/死孢囊数，并可查看每张图的标注预览 |
| 多语言与主题 | 中文 / English、深色 / 浅色主题、80%~120% 界面缩放 |

---

## 目录结构

```
NemaCounter-master/
├── Nemacounter_gui.py          # GUI 主程序入口
├── Nemacounter_detection.py    # 检测命令行入口
├── Nemacounter_edition.py      # 手动编辑命令行入口
├── Nemacounter_segmentation.py # 分割命令行入口
├── Nemacounter_gui.spec        # PyInstaller 打包配置
├── build.py                    # 打包脚本（自动维护 conf/icon.ico）
├── nemacounter/                # 核心业务模块（见 doc/ARCHITECTURE.md）
│   ├── argsparsers.py          # 命令行参数
│   ├── common.py               # 公共工具（图像读写、汇总表等）
│   ├── deduplication.py        # 跨图片去重
│   ├── detection.py            # YOLOv5 检测流程
│   ├── edition.py              # 标注编辑流程
│   ├── evaluation.py           # 准确率评估
│   ├── overlay_labels.py       # 从画框图片生成训练数据集
│   ├── project_web.py          # 项目汇总网页生成
│   ├── retrain.py              # 再训练与评分
│   ├── segmentation.py         # SAM 分割流程
│   └── utils.py                # 杂项工具
├── hooks/                      # PyInstaller 自定义 hook
├── conf/                       # 配置文件与图标资源
│   ├── config.ini              # 模型路径配置
│   └── icon.ico                # 程序图标（由 build.py 自动维护）
├── models/                     # 模型权重（不入库，需自行下载）
├── data/                       # 少量示例图像
├── doc/                        # 文档与 PDF 手册
└── requirements_*.txt          # 各平台依赖清单
```

---

## 快速开始

### 1. 环境要求

- Python 3.10（推荐 Conda 环境）
- Windows 10/11 或 Linux
- 推荐 NVIDIA GPU + CUDA（纯 CPU 也可运行，速度较慢）

### 2. 安装依赖

```bash
conda create -n PCNCounter python=3.10
conda activate PCNCounter

# Windows
pip install -r requirements_windows.txt

# Linux
pip install -r requirements_linux.txt
```

国内网络可使用镜像源，例如：

```bash
pip install -r requirements_windows.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 准备模型权重

模型文件体积较大（SAM 约 2.4 GB），**不包含在本仓库中**，请下载后放入 `models/` 目录：

| 模型 | 下载地址 | 本地文件示例 |
|------|----------|--------------|
| SAM | https://iastate.box.com/s/akpql0jlvbd5mmw26e2lgya4ul9h1xua | `models/sam_vit_h_4b8939.pth` |
| YOLOv5 检测模型 | https://iastate.box.com/s/e9kfpkjkrfpye0wgje205023xpcmcgvs | `models/原始模型.pt` |

`conf/config.ini` 中可调整模型路径：

```ini
[Models]
yolomodel_path = models/
seganymodel_path = models/sam_vit_h_4b8939.pth
```

### 4. 运行

```bash
python Nemacounter_gui.py
```

命令行方式（高级用户）：

```bash
python Nemacounter_detection.py --help
python Nemacounter_edition.py --help
python Nemacounter_segmentation.py --help
```

### 5. 打包为桌面程序

```bash
python build.py
```

产物位于 `dist/PCNCounter/`，请整目录部署，不要只替换 `PCNCounter.exe`。`build.py` 会从 `conf/` 下的图片自动重建 `conf/icon.ico` 并用于 exe 图标。

---

## 输出说明

检测结果固定写入程序根目录下的 `project/<项目名>/`，同名项目自动追加时间戳，避免覆盖历史任务：

```
project/
├── index.html                 # 项目汇总入口
├── web/
│   ├── tasks.json             # 任务索引
│   ├── favicon.png            # 网页图标
│   ├── annotations/           # 标注预览图
│   └── task_*.html            # 任务详情页
└── <项目名>/
    ├── *_globinfo.csv         # 逐目标检测结果
    ├── *_globinfo_dedup.csv   # 去重结果
    ├── *_summary.csv          # 逐图片汇总
    └── img/bounding_boxes/    # 带框可视化图片
```

在 GUI 检测页的“项目设置”卡片中点击“查看项目汇总”即可用系统默认浏览器打开 `project/index.html`。

---

## 文档索引

- [中文用户指南](doc/User_Guide_CN.md) — 面向实验室操作人员的完整使用说明
- [English User Guide](doc/User_Guide_EN.md) — English usage guide
- [详细设计说明书](doc/PCNCounter_设计说明书.md) — 需求、模块设计与测试
- [架构与模块说明](doc/ARCHITECTURE.md) — 代码结构、数据流与关键函数
- [开发与贡献指南](doc/DEVELOPMENT.md) — 环境搭建、测试、打包与提交规范
- [PDF 用户手册](doc/pdf/How_to_use_PCNCounter.pdf)

---

## 许可证

见 [LICENSE](LICENSE)。模型权重的许可条款以各自发布方为准。

---

## 致谢

- [YOLOv5](https://github.com/ultralytics/yolov5) — 目标检测
- [Segment Anything](https://github.com/facebookresearch/segment-anything) — 目标分割
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) — 现代化 GUI
