# PCNCounter User Guide

## Overview

PCNCounter (Potato Cyst Nematode Counter) is a versatile tool designed for potato cyst nematode detection, manual edition, and object segmentation using sequentially YOLOv5 Object Detection, OpenCV library and Segment Anything Model.

## Features

| Module | Description |
|--------|-------------|
| 🎯 **Object Detection** | Auto-detect potato cyst nematodes using YOLOv5 |
| ✏️ **Manual Edition** | Manually correct detection results |
| ✂️ **Object Segmentation** | Precise segmentation using SAM model |

## Installation

### Windows

1. **Download and Install Python**
   - Download from https://www.python.org/downloads/windows/
   - Don't forget to "Add Python to PATH"

2. **Download and Install Anaconda**
   - Download from https://www.anaconda.com/products/individual

3. **Clone the project folder**
   - Download from GitHub

4. **Download Model Files**
   - SAM model: https://iastate.box.com/s/akpql0jlvbd5mmw26e2lgya4ul9h1xua
   - Detection model: https://iastate.box.com/s/e9kfpkjkrfpye0wgje205023xpcmcgvs
   - Place files in `models/` folder

5. **Create and Activate Environment**
   ```bash
   conda create -n PCNCounter python=3.10
   conda activate PCNCounter
   pip install -r requirements_windows.txt
   ```

### Linux

```bash
conda create -n PCNCounter python=3.10
conda activate PCNCounter
pip install -r requirements_linux.txt
```

## Running the Software

```bash
python Nemacounter_gui.py
```

## GUI Usage

### Left Sidebar Settings

| Setting | Description |
|---------|-------------|
| Use GPU | Toggle GPU usage |
| Max CPU | Set CPU cores for processing |
| Appearance | Light/Dark/System mode |
| UI Scaling | Adjust UI scale |
| YOLO Model | Select detection model |

### Object Detection Tab

1. Enter project name
2. Select input image directory
3. Select output directory
4. Adjust confidence threshold (default: 0.5)
5. Adjust overlap threshold (default: 0.3)
6. Toggle overlay image saving
7. Click "Start Detection"

### Manual Edition Tab

1. Enter project name
2. Select globinfo.csv file
3. Select output directory
4. Click "Start Edition"

**Controls:**
- Left click: Add new detection
- Right click: Delete detection
- Drag: Move bounding box
- Drag corner: Resize bounding box

### Object Segmentation Tab

1. Select globinfo.csv file
2. Toggle overlay saving
3. Click "Start Segmentation"

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| OS | Windows 10 / Linux | Windows 11 |
| Python | 3.10+ | 3.10/3.11 |
| RAM | 8 GB | 16 GB+ |
| GPU | Optional | NVIDIA CUDA |

## Troubleshooting

**Q: No detection results?**
- Lower confidence threshold
- Check image quality
- Verify model files

**Q: GPU not available?**
- Install NVIDIA drivers
- Install CUDA and cuDNN
- Verify PyTorch CUDA support

## License

For research use only.
