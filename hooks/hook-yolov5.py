from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# 收集 yolov5 的所有数据文件和子模块
datas = collect_data_files('yolov5')
hiddenimports = collect_submodules('yolov5')

# 添加必要的隐藏导入
hiddenimports += [
    'yolov5.models',
    'yolov5.models.common',
    'yolov5.models.experimental',
    'yolov5.models.yolo',
    'yolov5.utils',
    'yolov5.utils.callbacks',
    'yolov5.utils.general',
    'yolov5.utils.loss',
    'yolov5.utils.metrics',
    'yolov5.utils.plots',
    'yolov5.utils.torch_utils',
    # yolov5 依赖的外部包（PyInstaller 可能遗漏的）
    'pkg_resources',
    'pkg_resources._vendor',
    'pkg_resources._vendor.packaging',
    'pkg_resources._vendor.packaging.version',
    'pkg_resources._vendor.pyparsing',
    'pkg_resources._vendor.more_itertools',
    'pkg_resources.extern',
    'setuptools',
    'torchvision',
    'yaml',
    'tqdm',
    'seaborn',
]
