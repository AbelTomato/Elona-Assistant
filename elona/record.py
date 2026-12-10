"""录制：把一次真实运行落成可回放的样本。

产物结构：

    runs/<name>/
        meta.json       串号、视口、模板配置哈希、开始时间
        index.jsonl     每帧一行：{ts, frame, obs, action, note}
        frames/*.png    原始截图（不是逻辑图，回放时要重跑视口映射）

原则：录原始截图，不录归一化后的图——否则视口算法一改，旧样本就废了。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .models import Action, Observation


class Recorder:
    def __init__(self, root: Path, name: str) -> None:
        self.dir = Path(root) / name
        self.frames = self.dir / "frames"

    def open(self, meta: dict) -> None:
        raise NotImplementedError

    def add(self, image: np.ndarray, obs: Observation, action: Action | None = None,
            *, note: str = "") -> None:
        raise NotImplementedError

    def close(self) -> Path:
        """返回样本目录。"""
        raise NotImplementedError


def load_sample(dir: Path) -> tuple[dict, list[dict]]:
    """读 meta + 逐帧索引；索引里的 obs/action 已反序列化。"""
    raise NotImplementedError


def iter_frames(dir: Path):
    """逐帧产出 (index_record, image)。大样本不一次性吃内存。"""
    raise NotImplementedError
