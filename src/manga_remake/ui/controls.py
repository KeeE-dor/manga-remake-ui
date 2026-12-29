"""ConfigV2 field bindings and desktop-only preferences."""
from enum import Enum

from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (QComboBox, QCheckBox, QDoubleSpinBox, QSpinBox, QFormLayout,
                             QGroupBox, QKeySequenceEdit, QVBoxLayout, QWidget, QLabel)
from ..domain import config as schema
from ..storage.files import config_dict


GROUPS = {
    "matching": ("匹配 · 需重新配对", "Matching · match again", {
        "raw_recursive":"递归底图", "top_recursive":"递归顶图", "matcher_id":"特征模型",
        "similar_threshold":"相似度阈值", "use_hungarian_matching":"一对一分配"}),
    "align": ("对齐及预处理 · 重算对齐", "Alignment · recompute alignment", {
        "algorithm_id":"对齐方法", "align_review_mae_threshold":"复核 MAE 阈值",
        "roma_warp_mode":"变形方式", "roma_nonrigid_strength":"非刚性强度",
        "align_resample_filter":"重采样", "top_tone_match":"色调匹配", "top_sharpen":"锐化"}),
    "mask": ("蒙版 · 重新分割", "Mask · recompute segmentation", {
        "model_id":"蒙版模型", "mask_coverage":"覆盖范围", "mask_expand":"扩张",
        "tiled_inference":"分块推理", "tile_size":"块边长", "tile_overlap":"重叠",
        "roma_refine":"对齐细化", "koharu_layout":"版面检测", "manual_mode":"手动蒙版"}),
    "output": ("输出 · 重新导出", "Output · export again", {
        "exporter_id":"导出方式", "output_format":"图像格式", "jpeg_quality":"JPEG 质量",
        "png_compress_level":"PNG 压缩", "conflict_policy":"冲突偏好（覆盖仍需确认）"}),
    "resource": ("设备 · 重建推理会话", "Device · reload sessions", {
        "use_gpu_directml":"优先 GPU", "allow_cpu_fallback":"允许 CPU 回退"}),
}
OPTIONS = dict(matcher_id=schema.SUPPORTED_MATCHER_IDS, algorithm_id=schema.SUPPORTED_ALIGN_IDS,
               model_id=schema.SUPPORTED_MASK_IDS, exporter_id=schema.SUPPORTED_EXPORTER_IDS)


def combo(items, value):
    box = QComboBox()
    for label, data in items:
        box.addItem(label, data)
    box.setCurrentIndex(max(0, box.findData(value)))
    return box


def control(key, value):
    if key in OPTIONS:
        return combo([(i.split(".")[-1], i) for i in sorted(OPTIONS[key])], value)
    if isinstance(value, Enum):
        return combo([(i.name.replace("_"," ").title(), i.value) for i in type(value)], value.value)
    if isinstance(value, bool):
        field = QCheckBox()
        field.setChecked(value)
        return field
    if isinstance(value, float):
        field = QDoubleSpinBox()
        field.setDecimals(4)
        field.setRange(0,1 if key=="similar_threshold" else 10000)
    else:
        field = QSpinBox()
        field.setRange(1 if key=="jpeg_quality" else 0, {"jpeg_quality":100,"png_compress_level":9}.get(key,65536))
    field.setValue(value)
    return field


def read(field):
    if isinstance(field, QComboBox):
        return field.currentData()
    if isinstance(field, QCheckBox):
        return field.isChecked()
    if isinstance(field, QKeySequenceEdit):
        return field.keySequence().toString()
    return field.value()


class Controls(QWidget):
    def __init__(self, cfg, ui, tr):
        super().__init__()
        self.cfg = cfg
        self.fields = {}
        layout = QVBoxLayout(self)
        for section, (cn,en,names) in GROUPS.items():
            group = QGroupBox(tr(cn,en))
            form = QFormLayout(group)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            for key,label in names.items():
                box = control(key, getattr(getattr(cfg,section),key))
                self.fields[section,key] = box
                form.addRow(tr(label,key.replace("_"," ").title()), box)
            layout.addWidget(group)
        layout.addWidget(QLabel(tr("界面 · 保存后重启生效", "Interface · restart after saving")))
        form = QFormLayout()
        layout.addLayout(form)
        self.desktop = dict(language=combo([("中文","zh"),("English","en")], ui.get("language","zh")),
                            color=combo([("Jade","jade"),("Iris","iris"),("Sky","sky")],ui.get("color","jade")),
                            zoom=combo([(f"{z}%",z) for z in (100,125,150,175,200)], ui.get("zoom",100)))
        for key, default in (("preview","Space"),("export","Ctrl+S"),("match","Ctrl+M")):
            self.desktop[key] = QKeySequenceEdit(QKeySequence(ui.get(key,default)))
        for key,box in self.desktop.items():
            form.addRow(tr(dict(language="语言",color="强调色",zoom="缩放",preview="预览",export="导出",match="配对")[key],
                           key.title()), box)

    def values(self, paths):
        state = config_dict(self.cfg)
        for (section,key), field in self.fields.items():
            state[section][key] = read(field)
        state["matching"].update(raw_dir=paths[0],candidate_dir=paths[1])
        state["output"].update(output_root=paths[2] or None,overwrite_existing_remake=False)
        ui = {key:read(box) for key,box in self.desktop.items()}
        if len({ui[k] for k in ("preview","export","match")} - {""}) != 3:
            raise ValueError("快捷键不能为空或重复 / Duplicate or empty shortcut")
        cfg = schema.load_config_dict(state)
        return cfg, ui
