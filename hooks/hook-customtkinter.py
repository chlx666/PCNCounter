from PyInstaller.utils.hooks import collect_submodules, collect_data_files

# 收集 customtkinter 所有子模块
hiddenimports = collect_submodules('customtkinter')

# 收集数据文件（主题JSON等）
datas = collect_data_files('customtkinter')

# 手动添加容易遗漏的重要子模块
hiddenimports += [
    'customtkinter',
    'customtkinter.windows',
    'customtkinter.windows.ctk_tk',
    'customtkinter.windows.ctk_toplevel',
    'customtkinter.windows.widgets',
    'customtkinter.windows.widgets.core_rendering',
    'customtkinter.windows.widgets.core_widget_classes',
    'customtkinter.windows.widgets.ctk_button',
    'customtkinter.windows.widgets.ctk_canvas',
    'customtkinter.windows.widgets.ctk_checkbox',
    'customtkinter.windows.widgets.ctk_combobox',
    'customtkinter.windows.widgets.ctk_entry',
    'customtkinter.windows.widgets.ctk_frame',
    'customtkinter.windows.widgets.ctk_label',
    'customtkinter.windows.widgets.ctk_optionmenu',
    'customtkinter.windows.widgets.ctk_progressbar',
    'customtkinter.windows.widgets.ctk_radiobutton',
    'customtkinter.windows.widgets.ctk_scrollbar',
    'customtkinter.windows.widgets.ctk_scrollable_frame',
    'customtkinter.windows.widgets.ctk_segmented_button',
    'customtkinter.windows.widgets.ctk_slider',
    'customtkinter.windows.widgets.ctk_switch',
    'customtkinter.windows.widgets.ctk_tabview',
    'customtkinter.windows.widgets.ctk_textbox',
    'customtkinter.windows.widgets.font',
    'customtkinter.windows.widgets.image',
    'customtkinter.windows.widgets.scaling',
    'customtkinter.windows.widgets.theme',
    'customtkinter.windows.widgets.utility',
    # 依赖
    'darkdetect',
    'packaging',
]

# 去重
hiddenimports = list(set(hiddenimports))
