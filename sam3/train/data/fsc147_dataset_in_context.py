# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

"""In-context (few-shot) counting dataset for FSC-147.

把“上下文示例 + 查询样本”组织成一个**类视频片段**：每个 datapoint 由
``num_context_examples + 1`` 帧组成，帧序为

    frame 0 .. num_context_examples-1 : 上下文/支撑示例
    frame num_context_examples         : 查询样本（需要计数的目标图）

每一帧都是一个完整 FSC-147 样本（图像 + 该图的实例级 GT point），并且每帧
都带一个 find query。后续可以直接把 SAM3 的视频 pipeline（多 stage forward /
video grounding）接进来：文本提示与视觉上下文通过逐帧特征 + 跨帧记忆传播。

上下文采样支持两种模式（``context_mode``）：

- ``"random"``（默认，改动最小、最快验证）：从全数据集随机抽 ``num_context_examples``
  张任意图像，不要求同类。每帧**保留自己的类名文本**（collator 逐帧 text_ids
  天然支持），即把 4 个独立的 counting 样本拼成一个类视频片段。
- ``"same_class"``：从与查询样本**同类别**的图像中抽上下文，4 帧共享同一类名
  文本，对应 FSS-SANSA 式的 few-shot 语义。

与 ``fsc147_dataset.Sam3ImageDataset`` 的唯一区别在于：
    - 复用了其图像/标注/密度图的加载逻辑（``load_queries``）；
    - 但 ``_load_datapoint`` 不再返回单图，而是返回多帧合并后的 ``Datapoint``。
变换（crop / resize / pad / normalize / density）都会按 ``datapoint.images`` 逐帧
生效，因此无需额外改造 transform。
"""

import random
from typing import List, Optional

from .fsc147_dataset import Datapoint, Sam3ImageDataset


SEED = 42


class Sam3ImageDatasetInContext(Sam3ImageDataset):
    def __init__(
        self,
        *args,
        num_context_examples: int = 3,
        context_mode: str = "random",
        **kwargs,
    ):
        """参数与 ``Sam3ImageDataset`` 完全一致，新增：

        Args:
            num_context_examples: 每个查询样本随机抽取的上下文示例数。最终
                每个 datapoint 为 ``num_context_examples + 1`` 帧的类视频片段。
            context_mode: ``"random"``（任意图）或 ``"same_class"``（同类图）。
        """
        super().__init__(*args, **kwargs)
        assert num_context_examples >= 0, "num_context_examples must be >= 0"
        assert context_mode in {"random", "same_class"}, (
            f"context_mode must be 'random' or 'same_class', got {context_mode!r}"
        )
        self.num_context_examples = int(num_context_examples)
        self.context_mode = context_mode
        self.num_frames = self.num_context_examples + 1

        # 上下文随机采样使用独立 rng，保证同一 epoch 内 worker 之间可复现。
        self.rng = random.Random(SEED)
        self._class_to_ids = {}
        if self.context_mode == "same_class":
            self._build_class_index()
        print(
            f"[fsc147_dataset_in_context] frames/datapoint={self.num_frames} "
            f"(context={self.num_context_examples}+query=1), "
            f"context_mode={self.context_mode}, "
            f"classes={len(self._class_to_ids)}, samples={len(self.ids)}"
        )

    # ------------------------------------------------------------------ #
    # 同类样本索引（仅 same_class 模式使用）
    # ------------------------------------------------------------------ #
    def _build_class_index(self) -> None:
        """构建 ``class_name -> [datapoint_id, ...]`` 映射。

        这里只读取 loader 的 query/annotation（纯内存操作），不加载图像。
        """
        self._class_to_ids = {}
        for datapoint_id in self.ids.tolist():
            class_name = self._get_class_name(datapoint_id)
            self._class_to_ids.setdefault(class_name, []).append(datapoint_id)

    def _get_class_name(self, datapoint_id: int) -> str:
        """从 loader 中读取某个 datapoint 的类别名。

        优先使用 loader 暴露的 ``get_class_name``；否则回退到解析 query 里的
        ``target_class_name`` / ``query_text``。UNIFIED_JSON_FROM_FILE 与
        COCO_FROM_JSON 都能被这个回退逻辑覆盖。
        """
        loader = self.coco
        if hasattr(loader, "get_class_name"):
            return loader.get_class_name(datapoint_id)

        queries, _ = loader.loadQueriesAndAnnotationsFromDatapoint(datapoint_id)
        for query in queries:
            class_name = query.get("target_class_name") or query.get("query_text")
            if class_name:
                return str(class_name)
        # 兜底：给每个样本一个唯一类别，避免同类索引为空。
        return f"__sample_{datapoint_id}__"

    # ------------------------------------------------------------------ #
    # epoch / rng
    # ------------------------------------------------------------------ #
    def set_curr_epoch(self, epoch: int):
        super().set_curr_epoch(epoch)
        self.rng.seed(SEED + epoch)

    def set_epoch(self, epoch: int):
        super().set_epoch(epoch)
        self.rng.seed(SEED + epoch)

    # ------------------------------------------------------------------ #
    # 上下文采样 + 多帧合并
    # ------------------------------------------------------------------ #
    def _sample_context_ids(
        self, query_id: int, class_name: Optional[str] = None
    ) -> List[int]:
        """为查询样本随机抽取 ``num_context_examples`` 个上下文样本。

        - ``"random"`` 模式：全数据集（排除查询自身）随机抽。
        - ``"same_class"`` 模式：同类别（排除查询自身）随机抽，同类不足时
          回退到全数据集，再不足则允许有放回采样。
        """
        if self.context_mode == "same_class":
            candidates = [
                i for i in self._class_to_ids.get(class_name, []) if i != query_id
            ]
            if not candidates:
                candidates = [i for i in self.ids.tolist() if i != query_id]
        else:
            candidates = [i for i in self.ids.tolist() if i != query_id]

        if not candidates:
            # 极端情况：数据集只有 1 个样本。
            candidates = [query_id]

        if len(candidates) < self.num_context_examples:
            context_ids = [
                self.rng.choice(candidates) for _ in range(self.num_context_examples)
            ]
        else:
            context_ids = self.rng.sample(candidates, self.num_context_examples)
        return context_ids

    def _load_datapoint(self, index: int) -> Datapoint:
        """加载查询样本 + 上下文样本，合并成类视频多帧 Datapoint。"""
        query_id = self.ids[index].item()

        if self.context_mode == "same_class":
            class_name = self._get_class_name(query_id)
            context_ids = self._sample_context_ids(query_id, class_name)
        else:
            context_ids = self._sample_context_ids(query_id)

        ordered_ids = context_ids + [query_id]  # [ctx0, ctx1, ctx2, query]

        datapoints: List[Datapoint] = []
        for datapoint_id in ordered_ids:
            pil_images, img_metadata = self._load_images(datapoint_id)
            queries, annotations = self.coco.loadQueriesAndAnnotationsFromDatapoint(
                datapoint_id
            )
            # 复用 fsc147_dataset 的 load_queries，保证 point / bbox / density
            # 的几何约定与现有图像 pipeline 完全一致。每帧的 query_text 保留
            # 各自类名（random 模式逐帧文本；same_class 模式自然同文本）。
            datapoints.append(
                self.load_queries(pil_images, annotations, queries, img_metadata)
            )

        return self._merge_datapoints(datapoints)

    def _merge_datapoints(self, datapoints: List[Datapoint]) -> Datapoint:
        """把多个单图 Datapoint 按帧序合并成一个多帧 Datapoint。"""
        images = []
        find_queries = []
        raw_images = []

        frame_offset = 0
        for frame_idx, datapoint in enumerate(datapoints):
            for img in datapoint.images:
                images.append(img)

            for query in datapoint.find_queries:
                # image_id 由单图内的局部索引平移到合并后的全局帧索引。
                query.image_id = query.image_id + frame_offset
                # 关键：把 query 的 stage 与帧对齐，collator 据此生成 N 个
                # FindStage（即视频 pipeline 的 N 个 stage）。
                query.query_processing_order = frame_idx
                if query.inference_metadata is not None:
                    query.inference_metadata.frame_index = frame_idx
                    # 上下文帧（非最后一帧）只用于条件化，不参与 val 评测；
                    # 只有最后一帧（query）作为真正的评测目标。该标记只在
                    # CountingMeter / PostProcessor 里消费，不影响训练 loss。
                    query.inference_metadata.is_conditioning_only = (
                        frame_idx < len(datapoints) - 1
                    )
                find_queries.append(query)

            if datapoint.raw_images is not None:
                raw_images.extend(datapoint.raw_images)

            frame_offset += len(datapoint.images)

        return Datapoint(
            find_queries=find_queries,
            images=images,
            raw_images=raw_images if raw_images else None,
        )
