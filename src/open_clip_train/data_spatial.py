"""
Spatial Triplet Dataset for CLIP-style Training

使用预计算的头尾实体向量对代替图片，与文本描述配对进行对比学习。
"""

import json
import logging
import os

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None


class SpatialTripletDataset(Dataset):
    """
    空间三元组数据集（向量对 + 文本）

    数据格式：
    - captions.csv: caption, head, relation, tail, label, label_idx
    - head_vectors.npy: (N, D) 头实体向量
    - tail_vectors.npy: (N, D) 尾实体向量
    - relations.json: 关系映射
    """

    def __init__(
        self,
        data_dir: str,
        tokenizer=None,
        split: str = 'train',
        relation_prompt: str = "spatial relation: ",
    ):
        """
        Args:
            data_dir: 转换后的数据目录
            tokenizer: 文本 tokenizer
            split: 数据集划分（train/val/test）
            relation_prompt: 关系标签的前缀提示
        """
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.split = split
        self.relation_prompt = relation_prompt

        logging.debug(f'Loading SpatialTripletDataset from {data_dir}')

        # 加载 captions
        import pandas as pd
        self.df = pd.read_csv(os.path.join(data_dir, 'captions.csv'))

        # 加载向量
        self.head_vectors = np.load(os.path.join(data_dir, 'head_vectors.npy'))
        self.tail_vectors = np.load(os.path.join(data_dir, 'tail_vectors.npy'))

        # 加载关系映射
        with open(os.path.join(data_dir, 'relations.json'), 'r', encoding='utf-8') as f:
            self.relations = json.load(f)

        logging.debug(f'Loaded {len(self.df)} samples')
        logging.debug(f'Head vectors shape: {self.head_vectors.shape}')
        logging.debug(f'Tail vectors shape: {self.tail_vectors.shape}')

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # 获取向量对
        head_vec = torch.from_numpy(self.head_vectors[idx]).float()
        tail_vec = torch.from_numpy(self.tail_vectors[idx]).float()

        # 文本描述
        caption = str(row['caption'])

        # 关系标签（可用于分类监督）
        relation = str(row['relation'])
        relation_idx = int(row['label_idx'])

        # Tokenize 文本
        if self.tokenizer is not None:
            text_tokens = self.tokenize([caption])[0]
        else:
            text_tokens = caption

        return head_vec, tail_vec, text_tokens, relation_idx, relation


class SpatialTripletDatasetWithPrompt(Dataset):
    """
    使用 prompt 模板的数据集，将关系作为标签文本返回
    """

    def __init__(
        self,
        data_dir: str,
        tokenizer=None,
        prompt_template: str = "The spatial relation between {head} and {tail} is {relation}.",
    ):
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.prompt_template = prompt_template

        import pandas as pd
        self.df = pd.read_csv(os.path.join(data_dir, 'captions.csv'))
        self.head_vectors = np.load(os.path.join(data_dir, 'head_vectors.npy'))
        self.tail_vectors = np.load(os.path.join(data_dir, 'tail_vectors.npy'))

        with open(os.path.join(data_dir, 'relations.json'), 'r', encoding='utf-8') as f:
            self.relations_data = json.load(f)

        self.num_relations = self.relations_data['num_relations']
        self.relation_to_idx = self.relations_data['relation_to_idx']

        # 创建各关系的 prompt 描述
        self.relation_prompts = {
            rel: f"spatial relation: {rel}"
            for rel in self.relation_to_idx.keys()
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        head_vec = torch.from_numpy(self.head_vectors[idx]).float()
        tail_vec = torch.from_numpy(self.tail_vectors[idx]).float()

        head = str(row['head'])
        tail = str(row['tail'])
        relation = str(row['relation'])
        relation_idx = int(row['label_idx'])

        # 使用 prompt 模板生成文本
        text_with_prompt = self.prompt_template.format(
            head=head, tail=tail, relation=relation
        )
        relation_text = self.relation_prompts[relation]

        # Tokenize
        if self.tokenizer is not None:
            text_tokens = self.tokenize([text_with_prompt])[0]
            relation_tokens = self.tokenize([relation_text])[0]
        else:
            text_tokens = text_with_prompt
            relation_tokens = relation_text

        return head_vec, tail_vec, text_tokens, relation_tokens, relation_idx


def get_spatial_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    """
    创建空间三元组数据集的 DataLoader

    与 open_clip_train/data.py 中的 get_csv_dataset 接口兼容
    """
    from open_clip_train.data import DataInfo, SharedEpoch
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    data_dir = args.train_data if is_train else args.val_data

    dataset = SpatialTripletDataset(
        data_dir=data_dir,
        tokenizer=tokenizer,
        split='train' if is_train else 'val'
    )

    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )

    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    shared_epoch = SharedEpoch(epoch=epoch) if is_train else None

    return DataInfo(dataloader, sampler, shared_epoch)


# 注册新的数据集类型
def get_dataset_fn(data_path, dataset_type):
    from open_clip_train.data import get_wds_dataset, get_csv_dataset
    if dataset_type == "spatial":
        return get_spatial_dataset
    elif dataset_type == "webdataset":
        return get_wds_dataset
    elif dataset_type == "csv":
        return get_csv_dataset
    # ... 其他类型
