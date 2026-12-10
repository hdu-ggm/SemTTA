import inspect
import json
import logging
import os
from typing import List

import numpy as np

from basicts.data import TimeSeriesForecastingDataset


class TrafficExpandDataset(TimeSeriesForecastingDataset):
    def __init__(self, dataset_name: str, train_val_test_ratio: List[float], mode: str, input_len: int, output_len: int, \
        overlap: bool = False, logger: logging.Logger = None) -> None:
        super().__init__(dataset_name, train_val_test_ratio, mode, input_len, output_len, overlap, logger)

        # 新增：mask 文件路径
        self.mask_file_path = f'datasets/{dataset_name}/mask.dat'
        # 新增：加载 mask 数据
        self.mask = self._load_mask()



    def _load_mask(self) -> np.ndarray:
        if not os.path.exists(self.mask_file_path):
            if self.logger: self.logger.warning(f"Mask file not found at {self.mask_file_path}. Using all ones.")
            # 如果不存在 mask 文件，返回全 1 矩阵以免报错
            return np.ones(tuple(self.description['shape']), dtype='float32')

        try:
            # 假设 mask 的形状和 data 一致 (L, N, 1)
            mask = np.memmap(self.mask_file_path, dtype='float32', mode='r', shape=tuple(self.description['mask_shape']))
        except Exception as e:
            raise ValueError(f'Error loading mask file: {self.mask_file_path}') from e

        return self._split_data_by_mode(mask)

    def _split_data_by_mode(self, arr: np.ndarray) -> np.ndarray:
        total_len = len(arr)
        valid_len = int(total_len * self.train_val_test_ratio[1])
        test_len = int(total_len * self.train_val_test_ratio[2])
        train_len = total_len - valid_len - test_len

        if self.mode == 'train':
            offset = self.output_len if self.overlap else 0
            return arr[:train_len + offset].copy()
        elif self.mode == 'valid':
            offset_left = self.input_len - 1 if self.overlap else 0
            offset_right = self.output_len if self.overlap else 0
            return arr[train_len - offset_left : train_len + valid_len + offset_right].copy()
        else:  # test
            offset = self.input_len - 1 if self.overlap else 0
            return arr[train_len + valid_len - offset:].copy()

    def __getitem__(self, index: int) -> dict:
        """
        修改：在返回字典中加入 mask
        """
        # 流量数据切片
        history_data = self.data[index: index + self.input_len]
        future_data = self.data[index + self.input_len: index + self.input_len + self.output_len]

        # Mask 数据切片（取对应预测时间段的 Mask）
        # 我们主要关心预测阶段哪些节点是无效的，所以取 future 部分对应的 mask
        target_mask = self.mask[index + self.input_len: index + self.input_len + self.output_len]

        return {
            'inputs': history_data,
            'target': future_data,
            'mask': target_mask  # 新增返回
        }