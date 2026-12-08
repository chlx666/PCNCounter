"""
project 目录任务网页：
- project/index.html             任务列表
- project/web/task_*.html        每次任务的图片详情
- project/web/tasks.json         任务记录
- project/web/annotations/...    用于点击打开的标注预览图
"""

import cv2
import html
import json
import os
import re
import sys
from datetime import datetime
from urllib.parse import quote

import pandas as pd

import nemacounter.common as common


def get_base_path():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_root(base_path=None):
    root = os.path.join(base_path or get_base_path(), 'project')
    os.makedirs(root, exist_ok=True)
    return root


def safe_name(name):
    text = str(name or '').strip()
    text = re.sub(r'[\\/:*?"<>|]+', '_', text).strip(' .')
    return text or '未命名项目'


def unique_project_dir(base_path, project_name):
    """返回 (输出根目录, 实际项目名, 项目目录)，同名时自动加时间后缀"""
    root = project_root(base_path)
    name = safe_name(project_name)
    target = os.path.join(root, name)
    try:
        os.makedirs(target, exist_ok=False)
        return root, name, target
    except FileExistsError:
        pass
    suffix = datetime.now().strftime('%Y%m%d_%H%M%S')
    name2 = f"{name}_{suffix}"
    target2 = os.path.join(root, name2)
    idx = 1
    while True:
        try:
            os.makedirs(target2, exist_ok=False)
            break
        except FileExistsError:
            target2 = os.path.join(root, f"{name2}_{idx}")
            idx += 1
    return root, os.path.basename(target2), target2


def _icon_source_paths(base_path):
    """按优先级收集 conf 下的图标来源"""
    names = ('icon.ico', 'iconnemacounter .ico',
             'Snipaste_2026-05-19_11-08-20.jpg')
    paths = []
    if getattr(sys, 'frozen', False):
        meipass = getattr(sys, '_MEIPASS', '')
        if meipass:
            paths.extend(os.path.join(meipass, 'conf', n) for n in names)
        paths.extend(os.path.join(base_path, '_internal', 'conf', n) for n in names)
    paths.extend(os.path.join(base_path, 'conf', n) for n in names)

    result = []
    for path in paths:
        if path not in result:
            result.append(path)
    return result


def _ensure_web_icon(root, base_path=None):
    """把 conf 图片复制/转换为网页可用的 favicon.png"""
    if base_path is None:
        absolute = os.path.abspath(root)
        base_path = (os.path.dirname(absolute)
                     if os.path.basename(absolute).lower() == 'project'
                     else get_base_path())
    web = os.path.join(root, 'web')
    os.makedirs(web, exist_ok=True)
    target = os.path.join(web, 'favicon.png')
    sources = [p for p in _icon_source_paths(base_path) if os.path.exists(p)]
    if not sources:
        return ''
    newest = max(os.path.getmtime(p) for p in sources)
    if os.path.exists(target) and os.path.getmtime(target) >= newest:
        return target

    for src in sources:
        try:
            from PIL import Image
            with Image.open(src) as im:
                img = im.convert('RGBA')
            side = max(img.size)
            canvas = Image.new('RGBA', (side, side), (0, 0, 0, 0))
            canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
            canvas.resize((64, 64), Image.LANCZOS).save(target, format='PNG')
            return target
        except Exception:
            continue
    return ''


def _web_dirs(root):
    web = os.path.join(root, 'web')
    ann = os.path.join(web, 'annotations')
    os.makedirs(ann, exist_ok=True)
    _ensure_web_icon(root)
    return web, ann


def _tasks_path(root):
    return os.path.join(root, 'web', 'tasks.json')


def _read_tasks(root):
    path = _tasks_path(root)
    if not os.path.exists(path):
        return []
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_json(path, data):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _resolve_image_path(path, globinfo_path=None):
    path = str(path or '').strip()
    if not path:
        return ''
    if os.path.isabs(path) and os.path.exists(path):
        return path
    candidates = []
    if globinfo_path:
        candidates.append(os.path.join(os.path.dirname(globinfo_path), path))
        candidates.append(os.path.join(os.path.dirname(globinfo_path),
                                       os.path.basename(path)))
    candidates.append(path)
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return ''


def _draw_preview(src_path, boxes, out_path):
    """生成带框预览图；boxes: [(x1,y1,x2,y2,class_id), ...]"""
    if not src_path:
        return False
    img = common.imread_unicode(src_path)
    if img is None:
        return False
    h, w = img.shape[:2]
    scale = min(1.0, 1600.0 / max(1, w, h))
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for box in boxes:
        try:
            x1, y1, x2, y2 = [int(round(float(v) * scale)) for v in box[:4]]
            cls = int(box[4]) if len(box) > 4 else 1
        except (TypeError, ValueError):
            continue
        color = (0, 255, 0) if cls == 0 else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    return common.imwrite_unicode(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


def build_entries_from_globinfo(globinfo_paths, task_id, root, label_prefix='',
                                index_offset=0):
    """由 globinfo 生成详情条目，并生成可点击的标注预览图"""
    if isinstance(globinfo_paths, (str, bytes)):
        globinfo_paths = [globinfo_paths]
    entries = []
    _, ann_root = _web_dirs(root)
    ann_dir = os.path.join(ann_root, task_id)
    os.makedirs(ann_dir, exist_ok=True)
    next_index = int(index_offset or 0)

    for ginfo in globinfo_paths:
        if not ginfo or not os.path.exists(ginfo):
            continue
        try:
            df = pd.read_csv(ginfo)
        except Exception:
            continue
        if df.empty or 'img_id' not in df.columns:
            continue

        group_iter = df.groupby('img_id', sort=False)
        added = 0
        for offset, (img_id, group) in enumerate(group_iter):
            idx = next_index + offset
            added += 1
            prefix = f"{label_prefix}/" if label_prefix else ''
            name = os.path.basename(str(img_id))
            boxes = []
            for _, row in group.iterrows():
                try:
                    boxes.append((row['xmin'], row['ymin'], row['xmax'], row['ymax'],
                                  int(row.get('class', 1))))
                except Exception:
                    continue
            live = sum(1 for b in boxes if b[4] == 0)
            dead = sum(1 for b in boxes if b[4] != 0)
            src = _resolve_image_path(img_id, ginfo)
            preview_name = f"{idx:04d}_{safe_name(name)}.jpg"
            preview = os.path.join(ann_dir, preview_name)
            preview_ok = _draw_preview(src, boxes, preview)
            entries.append({
                'name': prefix + name,
                'source': src,
                'preview': f"web/annotations/{task_id}/{preview_name}" if preview_ok else '',
                'total': len(boxes),
                'live': live,
                'dead': dead,
                'confidence': round(float(group['confidence'].mean()), 4)
                              if 'confidence' in group.columns else None,
            })
        next_index += added
    return entries


def build_entries_from_summary(summary_paths, task_id, root, label_prefix='',
                               index_offset=0):
    """globinfo 缺失/为空时，用 summary 表兜底生成图片条目"""
    if isinstance(summary_paths, (str, bytes)):
        summary_paths = [summary_paths]
    entries = []
    _, ann_root = _web_dirs(root)
    ann_dir = os.path.join(ann_root, task_id)
    os.makedirs(ann_dir, exist_ok=True)
    next_index = int(index_offset or 0)

    for summary in summary_paths or []:
        if not summary or not os.path.exists(summary):
            continue
        try:
            df = pd.read_csv(summary)
        except Exception:
            continue
        if df.empty or 'img_id' not in df.columns:
            continue
        prefix = f"{label_prefix}/" if label_prefix else ''

        for offset, (_, row) in enumerate(df.iterrows()):
            idx = next_index + offset
            img_id = row['img_id']
            name = os.path.basename(str(img_id))

            def first_int(keys):
                for key in keys:
                    if key in df.columns:
                        try:
                            return int(float(row.get(key, 0) or 0))
                        except (TypeError, ValueError):
                            return 0
                return 0

            live = first_int(('class_0_count', '活孢囊数量', 'live'))
            dead = first_int(('class_1_count', '死孢囊数量', 'dead'))
            total = first_int(('detection_count', '目标数', 'total'))
            if live or dead:
                total = live + dead

            confidence = None
            for key in ('confidence_mean', '平均置信度'):
                if key in df.columns:
                    try:
                        confidence = round(float(row.get(key)), 4)
                    except (TypeError, ValueError):
                        pass
                    break

            src = _resolve_image_path(img_id, summary)
            preview_name = f"{idx:04d}_{safe_name(name)}.jpg"
            preview = os.path.join(ann_dir, preview_name)
            preview_ok = _draw_preview(src, [], preview)
            entries.append({
                'name': prefix + name,
                'source': src,
                'preview': f"web/annotations/{task_id}/{preview_name}" if preview_ok else '',
                'total': total,
                'live': live,
                'dead': dead,
                'confidence': confidence,
            })
        next_index += len(df)
    return entries


def build_entries_from_annotated_data(annotated_data, task_id, root):
    """由再训练的 annotated_data 生成详情条目"""
    entries = []
    _, ann_root = _web_dirs(root)
    ann_dir = os.path.join(ann_root, task_id)
    os.makedirs(ann_dir, exist_ok=True)
    for idx, item in enumerate(annotated_data or []):
        if item.get('skipped'):
            continue
        img_path = item.get('img_path', '')
        boxes = item.get('boxes', []) or []
        live = sum(1 for b in boxes if int(b[4]) == 0)
        dead = len(boxes) - live
        src = _resolve_image_path(img_path)
        name = os.path.basename(str(img_path))
        preview_name = f"{idx:04d}_{safe_name(name)}.jpg"
        preview = os.path.join(ann_dir, preview_name)
        preview_ok = _draw_preview(src, boxes, preview)
        entries.append({
            'name': name,
            'source': src,
            'preview': f"web/annotations/{task_id}/{preview_name}" if preview_ok else '',
            'total': len(boxes),
            'live': live,
            'dead': dead,
            'confidence': None,
        })
    return entries


def _render_index(tasks, root):
    icon_link = ''
    logo = ''
    if _ensure_web_icon(root):
        icon_link = "<link rel='icon' type='image/png' href='web/favicon.png'>\n"
        logo = "<img class='logo' src='web/favicon.png' alt=''>"
    rows = []
    for task in sorted(tasks, key=lambda t: t.get('id', ''), reverse=True):
        detail = html.escape(task.get('detail', ''))
        rows.append(
            "<tr>"
            f"<td><a href='{detail}'>{html.escape(str(task.get('project', '')))}</a></td>"
            f"<td>{html.escape(str(task.get('time', '')))}</td>"
            f"<td>{html.escape(str(task.get('task_type', '')))}</td>"
            f"<td>{int(task.get('image_count', 0))}</td>"
            f"<td class='live'>{int(task.get('live', 0))}</td>"
            f"<td class='dead'>{int(task.get('dead', 0))}</td>"
            f"<td><a href='{detail}'>查看详情</a></td>"
            "</tr>"
        )
    if not rows:
        rows.append("<tr><td colspan='7' class='empty'>暂无任务记录</td></tr>")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
{icon_link}<title>PCNCounter 任务记录</title>
<style>
body{{font-family:"Microsoft YaHei",Arial,sans-serif;background:#f5f7fa;color:#243042;margin:32px;}}
h1{{color:#1b8a5a;margin-bottom:6px;}}
.logo{{width:36px;height:36px;vertical-align:middle;margin-right:8px;}}
p.sub{{color:#718096;margin-top:0;}}
table{{border-collapse:collapse;width:100%;background:#fff;box-shadow:0 2px 8px rgba(0,0,0,.08);}}
th,td{{padding:10px 12px;border-bottom:1px solid #edf0f4;text-align:center;font-size:14px;}}
th{{background:#1b8a5a;color:#fff;}}
tr:hover td{{background:#f2fbf7;}}
a{{color:#147d55;text-decoration:none;font-weight:600;}}
a:hover{{text-decoration:underline;}}
.live{{color:#16803c;font-weight:700;}}
.dead{{color:#c62828;font-weight:700;}}
.empty{{color:#9aa5b1;padding:28px;}}
</style>
</head>
<body>
<h1>{logo}PCNCounter 检测任务记录</h1>
<p class="sub">数据目录：{html.escape(root)}</p>
<table>
<tr><th>项目名</th><th>时间</th><th>任务</th><th>图片数</th><th>活孢囊</th><th>死孢囊</th><th>操作</th></tr>
{''.join(rows)}
</table>
</body>
</html>"""
    with open(os.path.join(root, 'index.html'), 'w', encoding='utf-8') as f:
        f.write(doc)


def _render_detail(task, root):
    icon_link = ''
    logo = ''
    if _ensure_web_icon(root):
        icon_link = "<link rel='icon' type='image/png' href='favicon.png'>\n"
        logo = "<img class='logo' src='favicon.png' alt=''>"
    detail_path = os.path.join(root, task.get('detail', ''))
    detail_dir = os.path.dirname(detail_path) or root
    rows = []
    for img in task.get('images', []):
        preview = img.get('preview', '')
        if preview:
            target = preview if os.path.isabs(preview) else os.path.join(root, preview)
            try:
                rel = os.path.relpath(target, detail_dir).replace(os.sep, '/')
            except Exception:
                rel = str(preview).replace(os.sep, '/')
            href = html.escape(quote(rel, safe='/'))
            link = f"<a href='{href}' target='_blank'>打开标注图</a>"
        else:
            link = '—'
        conf = img.get('confidence')
        conf_text = '' if conf is None else f"{conf:.4f}"
        rows.append(
            "<tr>"
            f"<td style='text-align:left'>{html.escape(str(img.get('name', '')))}</td>"
            f"<td>{int(img.get('total', 0))}</td>"
            f"<td class='live'>{int(img.get('live', 0))}</td>"
            f"<td class='dead'>{int(img.get('dead', 0))}</td>"
            f"<td>{html.escape(conf_text)}</td>"
            f"<td>{link}</td>"
            "</tr>"
        )
    if not rows:
        rows.append("<tr><td colspan='6' class='empty'>本次任务没有图片详情</td></tr>")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
{icon_link}<title>{html.escape(str(task.get('project', '')))} - 任务详情</title>
<style>
body{{font-family:"Microsoft YaHei",Arial,sans-serif;background:#f5f7fa;color:#243042;margin:32px;}}
h1{{color:#1b8a5a;}}
.logo{{width:36px;height:36px;vertical-align:middle;margin-right:8px;}}
.meta{{background:#fff;padding:14px 18px;border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,.06);margin-bottom:18px;}}
.meta span{{margin-right:24px;}}
table{{border-collapse:collapse;width:100%;background:#fff;box-shadow:0 2px 8px rgba(0,0,0,.08);}}
th,td{{padding:9px 12px;border-bottom:1px solid #edf0f4;text-align:center;font-size:14px;}}
th{{background:#1b8a5a;color:#fff;}}
tr:hover td{{background:#f2fbf7;}}
a{{color:#147d55;text-decoration:none;font-weight:600;}}
.live{{color:#16803c;font-weight:700;}}
.dead{{color:#c62828;font-weight:700;}}
.empty{{color:#9aa5b1;padding:28px;}}
.back{{display:inline-block;margin-bottom:14px;color:#147d55;text-decoration:none;font-weight:700;}}
</style>
</head>
<body>
<a class="back" href="../index.html">← 返回任务列表</a>
<h1>{logo}{html.escape(str(task.get('project', '')))}</h1>
<div class="meta">
<span>时间：{html.escape(str(task.get('time', '')))}</span>
<span>任务：{html.escape(str(task.get('task_type', '')))}</span>
<span>图片：{int(task.get('image_count', 0))} 张</span>
<span>活孢囊：<b class="live">{int(task.get('live', 0))}</b></span>
<span>死孢囊：<b class="dead">{int(task.get('dead', 0))}</b></span>
</div>
<table>
<tr><th>图片</th><th>目标数</th><th>活孢囊</th><th>死孢囊</th><th>平均置信度</th><th>标注图</th></tr>
{''.join(rows)}
</table>
</body>
</html>"""
    with open(detail_path, 'w', encoding='utf-8') as f:
        f.write(doc)


def register_task(base_path, project_name, task_type, project_dir, images,
                  live=None, dead=None, note='', task_id=None):
    """登记一次任务并重建静态网页"""
    root = project_root(base_path)
    web, _ = _web_dirs(root)
    now = datetime.now()
    task_id = task_id or now.strftime('%Y%m%d_%H%M%S_%f')
    detail_name = f"web/task_{task_id}.html"

    entries = [e for e in (images or []) if isinstance(e, dict)]
    if live is None:
        live = sum(int(e.get('live', 0)) for e in entries)
    if dead is None:
        dead = sum(int(e.get('dead', 0)) for e in entries)

    task = {
        'id': task_id,
        'project': project_name,
        'time': now.strftime('%Y-%m-%d %H:%M:%S'),
        'task_type': task_type,
        'image_count': len(entries),
        'live': int(live),
        'dead': int(dead),
        'project_dir': project_dir,
        'note': note,
        'detail': detail_name,
        'images': entries,
    }
    tasks = _read_tasks(root)
    tasks.append(task)
    _write_json(_tasks_path(root), tasks)
    _render_detail(task, root)
    _render_index(tasks, root)
    return os.path.join(root, 'index.html')


def register_detection_task(base_path, project_name, globinfo_paths,
                            project_dir, label_prefix='', summary_paths=None):
    task_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    web_root = project_root(base_path)
    entries = build_entries_from_globinfo(globinfo_paths, task_id,
                                          web_root, label_prefix)
    if not entries and summary_paths:
        entries = build_entries_from_summary(summary_paths, task_id, web_root,
                                             label_prefix)
    return register_task(base_path, project_name, '目标检测', project_dir, entries,
                         task_id=task_id)


def _preferred_globinfo(path):
    """统计模式优先使用去重后的 globinfo（若存在）"""
    path = str(path or '')
    if not path:
        return ''
    base, ext = os.path.splitext(path)
    if base.endswith('_globinfo'):
        dedup = f"{base}_dedup{ext}"
        if os.path.exists(dedup):
            return dedup
    return path


def register_statistics_task(base_path, project_name, subdirs, project_dir):
    web_root = project_root(base_path)
    task_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    all_entries = []
    index_offset = 0
    fallback_summaries = []
    for sd in subdirs or []:
        ginfo = _preferred_globinfo(sd.get('globinfo_path', ''))
        if ginfo and os.path.exists(ginfo):
            entries = build_entries_from_globinfo(ginfo, task_id, web_root,
                                                  sd.get('name', ''), index_offset)
            all_entries.extend(entries)
            index_offset += len(entries)

        sub_output = sd.get('sub_output_dir', '')
        sub_id = sd.get('sub_project_id', '')
        if sub_output:
            if sub_id:
                fallback_summaries.append(os.path.join(
                    sub_output, f"{sub_id}_summary.csv"))
            fallback_summaries.append(os.path.join(
                sub_output, f"{os.path.basename(sub_output)}_summary_dedup.csv"))

    if not all_entries and fallback_summaries:
        all_entries = build_entries_from_summary(
            fallback_summaries, task_id, web_root)
    return register_task(base_path, project_name, '统计模式检测', project_dir,
                         all_entries, task_id=task_id)


def register_retrain_task(base_path, project_name, annotated_data, global_stats,
                          dataset_dir):
    task_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    entries = build_entries_from_annotated_data(annotated_data, task_id,
                                                project_root(base_path))
    gs = global_stats or {}
    live = gs.get('final_live')
    dead = gs.get('final_dead')
    return register_task(base_path, project_name, '修改再训练', dataset_dir, entries,
                         live=live, dead=dead, task_id=task_id)


def _project_dir_candidates(project_dir, root):
    """兼容旧记录里多写了一层 project 的目录"""
    candidates = []
    if project_dir:
        candidates.append(os.path.normpath(project_dir))
        parts = os.path.normpath(project_dir).split(os.sep)
        for i in range(len(parts) - 1):
            if parts[i].lower() == 'project' and parts[i + 1].lower() == 'project':
                candidates.append(os.sep.join(parts[:i + 1] + parts[i + 2:]))
                break
        candidates.append(os.path.join(root, os.path.basename(
            os.path.normpath(project_dir))))
    result = []
    for path in candidates:
        if path and path not in result:
            result.append(path)
    return result


def _repair_empty_tasks(tasks, root):
    """旧任务若因目录写错导致 images 为空，打开汇总页时自动补救"""
    changed = False
    for task in tasks:
        if task.get('images'):
            continue
        task_id = task.get('id') or datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        for cand in _project_dir_candidates(task.get('project_dir', ''), root):
            if not os.path.isdir(cand):
                continue
            pid = os.path.basename(os.path.normpath(cand)) or task.get('project', '')
            globinfos = [p for p in (
                os.path.join(cand, f"{pid}_globinfo.csv"),
                os.path.join(cand, f"{pid}_globinfo_dedup.csv"),
            ) if os.path.exists(p)]
            summaries = [p for p in (
                os.path.join(cand, f"{pid}_summary.csv"),
                os.path.join(cand, f"{pid}_summary_dedup.csv"),
            ) if os.path.exists(p)]

            entries = build_entries_from_globinfo(globinfos, task_id, root)
            if not entries:
                entries = build_entries_from_summary(summaries, task_id, root)
            if entries:
                task['images'] = entries
                task['image_count'] = len(entries)
                task['live'] = sum(int(e.get('live', 0)) for e in entries)
                task['dead'] = sum(int(e.get('dead', 0)) for e in entries)
                task['project_dir'] = cand
                changed = True
                break
    if changed:
        _write_json(_tasks_path(root), tasks)
    return tasks


def open_index(base_path=None):
    root = project_root(base_path)
    path = os.path.join(root, 'index.html')
    tasks = _repair_empty_tasks(_read_tasks(root), root)
    _ensure_web_icon(root, base_path)
    for task in tasks:
        _render_detail(task, root)
    _render_index(tasks, root)
    try:
        if os.name == 'nt' and hasattr(os, 'startfile'):
            # 交给系统按 .html 关联程序打开，Edge 默认浏览器下更稳定
            os.startfile(os.path.abspath(path))
        else:
            import webbrowser
            from pathlib import Path
            webbrowser.open_new_tab(Path(os.path.abspath(path)).as_uri())
    except Exception:
        try:
            import webbrowser
            webbrowser.open_new_tab(
                'file:///' + quote(path.replace('\\', '/'), safe='/:')
            )
        except Exception:
            pass
    return path
