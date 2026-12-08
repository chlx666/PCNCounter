# 开发与贡献指南

本文档说明如何搭建开发环境、运行测试、打包发布以及提交贡献。使用前请先阅读 [README](../README.md) 和 [架构说明](ARCHITECTURE.md)。

---

## 1. 开发环境

### 1.1 基础环境

```bash
conda create -n PCNCounter python=3.10
conda activate PCNCounter
pip install -r requirements_windows.txt   # Windows
# 或 pip install -r requirements_linux.txt
```

本项目实际使用的 Conda 环境名为 `Nemacounter`，与文档中的 `PCNCounter` 完全等价，二者都只要求 Python 3.10。

### 1.2 模型文件

开发和运行都需要模型权重，下载方式见 README 的“准备模型权重”一节。请勿把 `.pt` / `.pth` 提交到仓库。

### 1.3 推荐的编辑器设置

- UTF-8 编码，LF 换行（仓库中已通过 `.gitattributes` 统一）
- Python 3.10 解释器指向上述 Conda 环境
- 不要在仓库根目录运行 GUI 测试时保存 `conf/gui_settings.ini`，该文件已被忽略

---

## 2. 代码组织约定

- 算法与业务流程放入 `nemacounter/`，GUI 入口只保留 `Nemacounter_gui.py`。
- 耗时操作通过 `progress_callback` / `log_callback` 回传进度，避免阻塞界面。
- 文件路径统一走 `common.imread_unicode()` / `imwrite_unicode()` 以支持中文路径。
- 资源路径统一走 `resource_path()`，兼容开发目录与打包后的 `_internal/`。
- 新增结果类型时，同步在 `project_web.py` 注册到汇总网页。

---

## 3. 测试

### 3.1 语法检查

```bash
python -m py_compile Nemacounter_gui.py nemacounter/*.py build.py
```

### 3.2 核心逻辑回归

仓库中的汇总网页逻辑可用合成数据验证，不依赖模型权重：

```python
import os, sys, tempfile
import pandas as pd
sys.path.insert(0, os.getcwd())
import nemacounter.project_web as pw

base = tempfile.mkdtemp(prefix='pcn_test_')
ginfo = os.path.join(base, 'a_globinfo.csv')
pd.DataFrame({
    'img_id': [os.path.join(base, 'a.jpg')],
    'xmin': [10], 'ymin': [10], 'xmax': [50], 'ymax': [50],
    'class': [0], 'confidence': [0.9],
}).to_csv(ginfo, index=False, encoding='utf-8-sig')

_, name, project_dir = pw.unique_project_dir(base, '测试项目')
index = pw.register_detection_task(base, name, [ginfo], project_dir)
assert os.path.exists(index)
```

### 3.3 GUI 手动验证清单

- 检测参数、工作模式卡片默认折叠，点击标题可展开/收起
- 修改检测参数后“保存设置”按钮点亮，点击后才写入 `conf/gui_settings.ini`
- “查看项目汇总”可用默认浏览器打开 `project/index.html`
- 详情页“打开标注图”链接可正常打开图片
- 同名项目不会覆盖历史任务

---

## 4. 打包

```bash
python build.py
```

- `build.py` 会先调用 `ensure_app_icon()`，从 `conf/` 下的图片重建 `conf/icon.ico`。
- PyInstaller 配置在 `Nemacounter_gui.spec`，通过 `collect_all('nemacounter')` 自动包含新模块。
- 产物在 `dist/PCNCounter/`，部署时必须整目录替换。

**常见问题**：如果 PyInstaller 在 `COLLECT` 阶段删除旧 `dist/PCNCounter` 失败（例如 exe 仍在运行或目录被占用），先关闭程序，再将旧目录改名后重新构建。

---

## 5. 故障排查

| 现象 | 排查方向 |
|------|----------|
| 汇总页图片数/计数为 0 | 查看检测日志中的“网页登记来源: … N 行 / M 张图片”；确认 `project` 路径未重复为 `project/project`；打开汇总页会触发 `_repair_empty_tasks()` 自动修复 |
| 详情页图片打不开 | 确认链接是相对详情页目录计算的 `annotations/...`，不是 `web/annotations/...` |
| 默认浏览器为 Edge 时页面打不开 | `open_index()` 使用 `os.startfile()` 按系统关联打开；非 Windows 回退到 `webbrowser` |
| 中文路径图片读取失败 | 统一使用 `common.imread_unicode()` / `imwrite_unicode()` |
| 模型加载失败 | 检查 `conf/config.ini` 路径，确认权重已下载到 `models/` |

---

## 6. 提交贡献

```bash
git clone <仓库地址>
cd NemaCounter-master
conda activate PCNCounter
git checkout -b feature/your-change

# 修改代码与文档后
python -m py_compile Nemacounter_gui.py nemacounter/*.py
git add .
git commit -m "feat: 简短描述"
git push origin feature/your-change
```

然后在 GitHub 上创建 Pull Request。提交前请确认：

1. 没有把模型权重、`dist/`、`build/`、本地设置文件提交进来。
2. 更新了受影响的文档（README / 架构说明 / 用户指南）。
3. 新增功能有对应的测试或手动验证记录。

---

## 7. 文档维护

| 文档 | 何时更新 |
|------|----------|
| `README.md` | 功能、安装、目录结构变化时 |
| `doc/User_Guide_CN.md` / `User_Guide_EN.md` | 操作流程或界面变化时 |
| `doc/ARCHITECTURE.md` | 模块职责、数据流、文件路径变化时 |
| `doc/DEVELOPMENT.md` | 开发环境、测试、打包方式变化时 |
| `doc/PCNCounter_设计说明书.md` | 需求或整体设计变更时 |
