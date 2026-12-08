r"""
PCNCounter 打包脚本
使用方法：python build.py
"""

import os
import sys
import shutil
import subprocess

# 自动使用当前运行 build.py 的 Python 解释器
PYTHON_EXE = sys.executable


def ensure_app_icon():
    """把 conf 下的图片规范成真正的 icon.ico，供 exe 和窗口复用"""
    target = os.path.join('conf', 'icon.ico')
    sources = (
        os.path.join('conf', 'iconnemacounter .ico'),
        os.path.join('conf', 'Snipaste_2026-05-19_11-08-20.jpg'),
        target,
    )

    def valid_ico(path):
        try:
            from PIL import Image
            with Image.open(path) as im:
                return im.format == 'ICO'
        except Exception:
            return False

    if valid_ico(target):
        return target

    for src in sources:
        if not os.path.exists(src):
            continue
        try:
            from PIL import Image
            with Image.open(src) as im:
                img = im.convert('RGBA')
            side = max(img.size)
            canvas = Image.new('RGBA', (side, side), (0, 0, 0, 0))
            canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            canvas.save(target, format='ICO',
                        sizes=[(256, 256), (128, 128), (64, 64),
                               (48, 48), (32, 32), (16, 16)])
            return target
        except Exception as e:
            print(f"转换图标失败 {src}: {e}")
    return None


def clean_build_dirs():
    """清理之前的构建目录"""
    dirs_to_clean = ['build', 'dist']
    for dir_name in dirs_to_clean:
        if os.path.exists(dir_name):
            print(f"正在清理 {dir_name} 目录...")
            shutil.rmtree(dir_name)

def build_exe():
    """使用 PyInstaller 构建 exe"""
    print(f"Python 解释器: {PYTHON_EXE}")
    
    # 使用 conf 下的图片生成/校验 exe 图标
    icon_path = ensure_app_icon()
    if not icon_path:
        print("警告: conf 下未找到可用图标，将使用默认图标")
    else:
        print(f"使用图标: {icon_path}")
    
    # 检查 PyInstaller 是否安装
    try:
        subprocess.check_call([PYTHON_EXE, "-m", "PyInstaller", "--version"], 
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("正在安装 PyInstaller...")
        subprocess.check_call([PYTHON_EXE, "-m", "pip", "install", "pyinstaller"])
    
    # 执行打包 - 使用 Nemacounter 环境的 Python
    cmd = [PYTHON_EXE, "-m", "PyInstaller", "Nemacounter_gui.spec", "--clean"]
    print(f"执行命令: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False)
    
    if result.returncode == 0:
        print("\n构建成功！")
        print("exe 文件位置: dist/PCNCounter/PCNCounter.exe")
    else:
        print("\n构建失败，请检查错误信息")
        sys.exit(1)

if __name__ == '__main__':
    print("=" * 50)
    print("PCNCounter 打包工具")
    print("=" * 50)
    
    # 清理旧构建
    clean_build_dirs()
    
    # 构建 exe
    build_exe()
    
    print("\n打包完成！")
