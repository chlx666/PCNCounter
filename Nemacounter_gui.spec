# -*- mode: python ; coding: utf-8 -*-
import os as _os
import sys as _sys

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

block_cipher = None

# 自动获取当前 Python 环境的所有 site-packages 路径
_site_packages = [p for p in _sys.path if 'site-packages' in p and _os.path.isdir(p)]
if not _site_packages:
    # 回退：使用 sysconfig
    import sysconfig as _sc
    _sp = _sc.get_paths().get('purelib', '')
    if _sp and _os.path.isdir(_sp):
        _site_packages = [_sp]
# SPECPATH 是 PyInstaller 提供的变量，指向 .spec 文件所在目录
_hooks_dir = _os.path.join(_os.path.dirname(_os.path.abspath(SPECPATH)), 'hooks')

# 收集关键包的所有内容
customtkinter_datas, customtkinter_binaries, customtkinter_hiddenimports = collect_all('customtkinter')
pil_datas, pil_binaries, pil_hiddenimports = collect_all('PIL')
nemacounter_datas, nemacounter_binaries, nemacounter_hiddenimports = collect_all('nemacounter')
yolov5_datas, yolov5_binaries, yolov5_hiddenimports = collect_all('yolov5')
segment_anything_datas, segment_anything_binaries, segment_anything_hiddenimports = collect_all('segment_anything')

# 收集子模块（collect_all 可能遗漏的）
customtkinter_submodules = collect_submodules('customtkinter')
yolov5_submodules = collect_submodules('yolov5')
yolov5_data_files = collect_data_files('yolov5')
segment_anything_submodules = collect_submodules('segment_anything')
segment_anything_data_files = collect_data_files('segment_anything')

a = Analysis(
    ['Nemacounter_gui.py'],
    pathex=_site_packages,
    binaries=[],
    datas=[
        ('models', 'models'),
        ('conf', 'conf'),
        ('doc', 'doc'),
    ] + customtkinter_datas + pil_datas + nemacounter_datas + yolov5_datas + yolov5_data_files + segment_anything_datas + segment_anything_data_files,
    hiddenimports=[
        'tkinter',
        'tkinter.ttk',
        'tkinter.messagebox',
        'tkinter.filedialog',
        'PIL',
        'PIL.Image',
        'customtkinter',
        'darkdetect',       # customtkinter 依赖
        'torch',
        'cv2',
        'numpy',
        'pandas',
        'scipy',
        'sklearn',
        'yolov5',
        'segment_anything',
        'setuptools',
        'pkg_resources',
    ] + customtkinter_hiddenimports + customtkinter_submodules + pil_hiddenimports + nemacounter_hiddenimports + yolov5_hiddenimports + yolov5_submodules + segment_anything_hiddenimports + segment_anything_submodules,
    hookspath=[_hooks_dir],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['PyQt5', 'PyQt5.QtCore', 'PyQt5.QtGui', 'PyQt5.QtWidgets'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='PCNCounter',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # 关闭控制台窗口
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='conf/icon.ico' if __import__('os').path.exists('conf/icon.ico') else None,
)

coll = COLLECT(
    exe,
    a.binaries + customtkinter_binaries + pil_binaries + nemacounter_binaries + yolov5_binaries + segment_anything_binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='PCNCounter',
)
