# PCNCounter 马铃薯孢囊线虫检测工具

## 概述

PCNCounter (Potato Cyst Nematode Counter) 是一款专为马铃薯孢囊线虫检测设计的工具，集成了目标检测、手动编辑和目标分割三大功能。软件采用 YOLOv5 目标检测模型、OpenCV 图像处理库和 SAM (Segment Anything Model) 分割模型。

## 系统要求

| 项目 | 最低要求 | 推荐配置 |
|------|---------|---------|
| 操作系统 | Windows 10 / Linux / macOS | Windows 11 |
| Python | 3.10+ | 3.10 或 3.11 |
| 内存 | 8 GB | 16 GB 或以上 |
| 显卡 | 无要求 | NVIDIA CUDA 支持的GPU |
| 存储空间 | 5 GB | 10 GB 或以上 |

## 安装指南

### Windows 系统

1. **下载并安装 Python**
   - 访问 https://www.python.org/downloads/windows/
   - 下载 Windows installer (x64)
   - **重要**: 安装时勾选 "Add Python to PATH"

2. **下载并安装 Anaconda**
   - 访问 https://www.anaconda.com/products/individual
   - 下载并安装 Anaconda

3. **下载项目文件**
   ```bash
   # 从GitHub克隆或下载项目
   # 将项目放在桌面或方便访问的位置
   ```

4. **下载模型文件**
   - SAM分割模型: https://iastate.box.com/s/akpql0jlvbd5mmw26e2lgya4ul9h1xua
   - 检测模型: https://iastate.box.com/s/e9kfpkjkrfpye0wgje205023xpcmcgvs
   - 将下载的 `.pth` 和 `.pt` 文件放入 `models/` 文件夹

5. **创建Conda环境**
   ```bash
   conda create -n PCNCounter python=3.10
   conda activate PCNCounter
   ```

6. **安装依赖**
   ```bash
   cd C:\Users\你的用户名\Desktop\PCNCounter
   pip install -r requirements_windows.txt
   ```

### Linux 系统

1. **安装 Python 和 conda**
   ```bash
   # 使用conda创建环境
   conda create -n PCNCounter python=3.10
   conda activate PCNCounter
   ```

2. **下载模型文件**（同Windows）

3. **安装依赖**
   ```bash
   pip install -r requirements_linux.txt
   ```

## 运行软件

每次使用软件时，按以下步骤操作：

```bash
# 1. 打开Anaconda Prompt
# 2. 激活环境
conda activate PCNCounter

# 3. 进入项目目录
cd C:\Users\你的用户名\Desktop\PCNCounter

# 4. 运行GUI
python Nemacounter_gui.py
```

## 使用教程

### 界面布局

软件界面分为：
- **左侧边栏**: 硬件设置、外观设置、模型选择
- **主区域**: 三个功能标签页（目标检测、手动编辑、目标分割）

### 目标检测

用于自动检测图像中的马铃薯孢囊线虫。

**操作步骤：**
1. 输入项目名称
2. 点击"选择"按钮选择包含待检测图像的文件夹
3. 点击"选择"按钮选择结果保存目录
4. 调整检测参数：
   - **置信度阈值**: 控制检测灵敏度（0.0-1.0）
   - **重叠阈值**: 控制框重叠过滤（0.0-1.0）
5. 如需保存带检测框的图像，开启"保存检测结果图像"
6. 点击"开始检测"按钮

**输出文件：**
- `globinfo_项目名.csv`: 检测结果数据
- `images_with_boxes/`: 带检测框的图像（如果开启）

### 手动编辑

对检测结果进行人工校正。

**操作步骤：**
1. 输入项目名称
2. 选择目标检测阶段生成的 `globinfo_项目名.csv` 文件
3. 选择输出目录
4. 点击"开始编辑"启动编辑工具

**编辑功能：**
- 左键点击: 添加新检测目标
- 右键点击: 删除检测目标
- 按住拖动: 调整边界框位置
- 按住角点拖动: 调整边界框大小

### 目标分割

对检测到的目标进行精细分割。

**操作步骤：**
1. 选择 globinfo.csv 文件（来自目标检测或手动编辑）
2. 如需保存分割结果图像，开启"保存分割结果图像"
3. 点击"开始分割"按钮
4. 等待进度条完成

**输出文件：**
- 分割掩码图像
- 彩色分割结果（如果开启保存选项）

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| 置信度阈值 | 0.5 | 只保留概率大于此值的检测结果 |
| 重叠阈值 | 0.3 | 过滤重叠度超过此值的重复检测框 |
| 最大CPU核心数 | -1 | -1表示使用所有可用核心 |

## 常见问题

**Q: 检测结果为空怎么办？**
- 降低置信度阈值
- 检查图像质量和格式
- 确认模型文件正确放置

**Q: GPU不可用？**
- 确认安装了NVIDIA驱动
- 确认安装了CUDA和cuDNN
- 检查PyTorch是否支持CUDA

**Q: 如何添加自定义模型？**
- 将新的 `.pt` 模型文件放入 `models/` 目录
- 重启软件后可在下拉菜单中选择

## 技术支持

如有问题或建议，请联系开发团队。

## 许可证

本软件仅供研究使用。
