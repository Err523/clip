"""
SpatialCLIP with GTE 完整训练脚本
"""

import os

os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"

import importlib.util
import sys

# 绕过 open_clip.__init__.py，直接加载 model_spatial_gte
spec = importlib.util.spec_from_file_location(
    "model_spatial_gte",
    os.path.join(os.path.dirname(__file__), "src/open_clip/model_spatial_gte.py"),
)
model_spatial_gte = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_spatial_gte)
SpatialCLIPWithGTE = model_spatial_gte.SpatialCLIPWithGTE

import json
import logging
import math
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class AverageMeter:
    """计算并存储平均值"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_clip_metrics(image_features, text_features, logit_scale):
    """计算 CLIP 指标"""
    metrics = {}
    logits_per_image = (logit_scale * image_features @ text_features.t()).detach().cpu()
    logits_per_text = logits_per_image.t().detach().cpu()

    logits = {"image_to_text": logits_per_image, "text_to_image": logits_per_text}
    ground_truth = torch.arange(len(text_features)).view(-1, 1)

    for name, logit in logits.items():
        ranking = torch.argsort(logit, descending=True)
        preds = torch.where(ranking == ground_truth)[1]
        preds = preds.detach().cpu().numpy()
        metrics[f"{name}_mean_rank"] = preds.mean() + 1
        metrics[f"{name}_R@1"] = np.mean(preds < 1)
        metrics[f"{name}_R@5"] = np.mean(preds < 5)

    return metrics


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    epoch,
    device="cuda",
    log_every=10,
    accum_freq=1,
    grad_clip_norm=None,
):
    """训练一个 epoch"""
    device = torch.device(device) if isinstance(device, str) else device
    model.train()
    loss_m = AverageMeter()
    batch_time_m = AverageMeter()
    data_time_m = AverageMeter()
    end = time.time()

    num_batches = len(dataloader)
    # 禁用 GradScaler，GTE 使用 bfloat16 与 AMP 不兼容
    scaler = None

    for i, batch in enumerate(dataloader):
        head_vectors, tail_vectors, texts, relation_idx, relation_text = batch
        head_vectors = head_vectors.to(device)
        tail_vectors = tail_vectors.to(device)
        texts = texts  # 原始文本列表

        data_time_m.update(time.time() - end)

        # 前向传播
        with torch.amp.autocast("cuda", enabled=(scaler is not None)):
            outputs = model(
                head_vectors=head_vectors,
                tail_vectors=tail_vectors,
                text_list=texts,
                output_dict=True,
            )
            # 转换为 float32 避免 bfloat16 与 GradScaler 不兼容
            image_features = outputs["image_features"].float()
            text_features = outputs["text_features"].float()
            logit_scale = outputs["logit_scale"].float()

            # Contrastive loss
            logits_per_image = logit_scale * image_features @ text_features.t()
            labels = torch.arange(len(image_features)).to(device)
            loss_i = F.cross_entropy(logits_per_image, labels)
            loss_t = F.cross_entropy(logits_per_image.t(), labels)
            loss = (loss_i + loss_t) / 2

        # 反向传播
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        optimizer.zero_grad()
        scheduler.step()

        # 更新 metrics
        loss_m.update(loss.item(), head_vectors.size(0))
        batch_time_m.update(time.time() - end)
        end = time.time()

        # Log
        if (i + 1) % log_every == 0:
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch} [{i + 1}/{num_batches}] "
                f"Loss: {loss_m.val:.4f} (avg: {loss_m.avg:.4f}) "
                f"Batch time: {batch_time_m.val:.3f}s "
                f"Data time: {data_time_m.val:.3f}s "
                f"LR: {lr:.6f}"
            )

    return loss_m.avg


@torch.no_grad()
def evaluate(model, dataloader, device):
    """评估模型"""
    model.eval()
    all_image_features = []
    all_text_features = []
    cumulative_loss = 0.0
    num_samples = 0

    for batch in dataloader:
        head_vectors, tail_vectors, texts, relation_idx, relation_text = batch
        head_vectors = head_vectors.to(device)
        tail_vectors = tail_vectors.to(device)
        texts = texts

        outputs = model(
            head_vectors=head_vectors,
            tail_vectors=tail_vectors,
            text_list=texts,
            output_dict=True,
        )
        # 转换为 float32 避免 bfloat16 问题
        image_features = outputs["image_features"].float()
        text_features = outputs["text_features"].float()
        logit_scale = outputs["logit_scale"].float()

        all_image_features.append(image_features.cpu())
        all_text_features.append(text_features.cpu())

        # 计算 loss
        logits_per_image = logit_scale * image_features @ text_features.t()
        labels = torch.arange(len(image_features)).to(device)
        loss = (
            F.cross_entropy(logits_per_image, labels)
            + F.cross_entropy(logits_per_image.t(), labels)
        ) / 2

        cumulative_loss += loss.item() * head_vectors.size(0)
        num_samples += head_vectors.size(0)

    # 拼接所有特征
    image_features_cat = torch.cat(all_image_features)
    text_features_cat = torch.cat(all_text_features)

    # 计算指标
    metrics = get_clip_metrics(
        image_features_cat,
        text_features_cat,
        logit_scale.cpu(),
    )
    metrics["val_loss"] = cumulative_loss / num_samples

    return metrics


class SpatialDataset(torch.utils.data.Dataset):
    """Spatial Triplet Dataset"""

    def __init__(self, data_dir, tokenizer=None, mode='train', split_ratio=0.2):
        """
        data_dir: 数据目录路径
        mode: 'train' 或 'val'，决定使用哪个子集
        split_ratio: 验证集比例，默认为 0.2
        """
        self.df = pd.read_csv(os.path.join(data_dir, "captions.csv"))
        self.head_vectors = np.load(os.path.join(data_dir, "head_vectors.npy"))
        self.tail_vectors = np.load(os.path.join(data_dir, "tail_vectors.npy"))

        # 根据 mode 划分索引
        indices = np.arange(len(self.df))
        np.random.seed(42)  # 固定种子保证可复现
        np.random.shuffle(indices)
        split_idx = int(len(indices) * (1 - split_ratio))

        if mode == 'train':
            self.indices = indices[:split_idx]
        else:  # mode == 'val'
            self.indices = indices[split_idx:]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        head_vec = torch.from_numpy(self.head_vectors[actual_idx]).float()
        tail_vec = torch.from_numpy(self.tail_vectors[actual_idx]).float()
        caption = str(self.df.iloc[actual_idx]["caption"])
        relation_idx = int(self.df.iloc[actual_idx]["label_idx"])
        relation = str(self.df.iloc[actual_idx]["relation"])
        return head_vec, tail_vec, caption, relation_idx, relation


def main():
    # 配置
    DATA_DIR = "clip_format"
    OUTPUT_DIR = "output_spatial_gte"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 训练超参数
    BATCH_SIZE = 32
    EPOCHS = 100
    LR = 1e-4
    WEIGHT_DECAY = 0.01
    WARMUP_EPOCHS = 1
    GRAD_CLIP_NORM = 1.0
    VAL_SPLIT_RATIO = 0.2  # 验证集比例
    VAL_FREQUENCY = 5  # 每隔 5 个 epoch 验证一次
    LOG_EVERY = 10

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 创建模型
    logger.info("Creating model...")
    model = SpatialCLIPWithGTE(
        embed_dim=256,
        vec_dim=256,
        device=DEVICE,
        use_gte_pretrained=True,
    )
    model.train()
    logger.info(
        f"Model created. Parameters: {sum(p.numel() for p in model.parameters()):,}"
    )

    # 创建训练数据集
    logger.info(f"Loading data from {DATA_DIR}...")
    train_dataset = SpatialDataset(DATA_DIR, mode='train', split_ratio=VAL_SPLIT_RATIO)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    logger.info(f"Train dataset size: {len(train_dataset)}, Batches: {len(train_dataloader)}")

    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    # 学习率调度器 - cosine annealing
    num_training_steps = len(train_dataloader) * EPOCHS
    num_warmup_steps = len(train_dataloader) * WARMUP_EPOCHS

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 训练
    logger.info(f"Starting training: {EPOCHS} epochs, batch_size={BATCH_SIZE}")
    logger.info(f"Total steps: {num_training_steps}, warmup steps: {num_warmup_steps}")

    best_loss = float("inf")
    training_start_time = time.time()

    for epoch in range(EPOCHS):
        epoch_start_time = time.time()

        # Train
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            device=DEVICE,
            log_every=LOG_EVERY,
            grad_clip_norm=GRAD_CLIP_NORM,
        )

        # 条件验证：每隔 val_frequency 个 epoch 验证一次
        if (epoch + 1) % VAL_FREQUENCY == 0:
            logger.info(f"Running validation at epoch {epoch + 1}...")
            val_dataset = SpatialDataset(DATA_DIR, mode='val', split_ratio=VAL_SPLIT_RATIO)
            val_dataloader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=0,
                pin_memory=True,
            )
            val_metrics = evaluate(model, val_dataloader, DEVICE)
            logger.info(
                f"Epoch {epoch + 1} Val Loss: {val_metrics['val_loss']:.4f}\n"
                f"  Val R@1: {val_metrics['image_to_text_R@1']:.4f}\n"
                f"  Val Mean Rank: {val_metrics['image_to_text_mean_rank']:.1f}"
            )
        else:
            val_metrics = None

        epoch_time = time.time() - epoch_start_time

        logger.info(
            f"\nEpoch {epoch + 1}/{EPOCHS} completed in {epoch_time:.1f}s\n"
            f"  Train Loss: {train_loss:.4f}"
        )

        # Save checkpoint (only when validation was run)
        if val_metrics is not None and val_metrics["val_loss"] < best_loss:
            best_loss = val_metrics["val_loss"]
            checkpoint_path = os.path.join(OUTPUT_DIR, "best_model.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_metrics["val_loss"],
                    "val_r@1": val_metrics["image_to_text_R@1"],
                },
                checkpoint_path,
            )
            logger.info(f"Saved best model to {checkpoint_path}")

    # 保存最后一个 epoch 的模型
    final_path = os.path.join(OUTPUT_DIR, "final_model.pt")
    torch.save(
        {
            "epoch": EPOCHS - 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        final_path,
    )

    total_time = time.time() - training_start_time
    logger.info(f"\nTraining completed in {total_time:.1f}s")
    logger.info(f"Best val loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
