"""
Spatial Triplet Training Module

用于训练带有预计算向量对（头尾实体向量）的 CLIP-style 模型。
替代图像编码器，使用预计算的实体向量进行对比学习。

用法:
    from train_spatial import train_one_epoch_spatial, evaluate_spatial

    # 替换原来的 train_one_epoch 调用
    train_one_epoch_spatial(model, data, loss, epoch, optimizer, scaler, scheduler, args, tb_writer)
    evaluate_spatial(model, data, epoch, args, tb_writer, tokenizer)
"""

import json
import logging
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.parallel.distributed import DistributedDataParallel

try:
    import wandb
except ImportError:
    wandb = None

from open_clip import get_input_dtype
from open_clip_train.distributed import is_master
from open_clip_train.precision import get_autocast


class AverageMeter:
    """Computes and stores the average and current value"""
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


def train_one_epoch_spatial(
    model,
    data,
    loss,
    epoch,
    optimizer,
    scaler,
    scheduler,
    args,
    tb_writer=None,
    loss_type="vector_triplet",
):
    """
    训练一轮（使用预计算向量对替代图像）

    Args:
        model: CLIP 模型，image encoder 会被预计算的头尾向量替代
        data: DataInfo，包含 dataloader
        loss: 损失函数
        epoch: 当前 epoch
        optimizer: 优化器
        scaler: 混合精度 scaler
        scheduler: 学习率调度器
        args: 训练参数
        tb_writer: TensorBoard writer
        loss_type: "vector_triplet" | "text_vector" | "multimodal"
            - vector_triplet: 用头尾向量计算关系向量，与文本描述对比
            - text_vector: 用文本特征与向量特征对比
    """
    device = torch.device(args.device)
    autocast = get_autocast(args.precision, device_type=device.type)
    input_dtype = get_input_dtype(args.precision)

    model.train()

    data['train'].set_epoch(epoch)
    dataloader = data['train'].dataloader
    num_batches_per_epoch = dataloader.num_batches // args.accum_freq
    sample_digits = math.ceil(math.log(dataloader.num_samples + 1, 10))

    if args.accum_freq > 1:
        accum_features = {}

    losses_m = {}
    batch_time_m = AverageMeter()
    data_time_m = AverageMeter()
    end = time.time()

    for i, batch in enumerate(dataloader):
        i_accum = i // args.accum_freq
        step = num_batches_per_epoch * epoch + i_accum

        if not args.skip_scheduler:
            scheduler(step)

        # ============ 解包数据 ============
        # SpatialTripletDataset 返回: head_vec, tail_vec, text_tokens, relation_idx, relation
        head_vectors, tail_vectors, texts, relation_idx, relation_text = batch

        head_vectors = head_vectors.to(device=device, dtype=input_dtype, non_blocking=True)
        tail_vectors = tail_vectors.to(device=device, dtype=input_dtype, non_blocking=True)
        texts = texts.to(device=device, non_blocking=True)

        data_time_m.update(time.time() - end)
        optimizer.zero_grad()

        # ============ 前向传播 ============
        if args.accum_freq == 1:
            with autocast():
                # 使用向量对计算关系向量，然后与文本对比
                model_out = forward_spatial(
                    model, head_vectors, tail_vectors, texts,
                    loss_type=loss_type, tokenizer=None
                )
                logit_scale = model_out["logit_scale"]
                losses = loss(**model_out, output_dict=True)

                total_loss = sum(losses.values())
                losses["loss"] = total_loss

            backward(total_loss, scaler)
        else:
            with torch.no_grad():
                with autocast():
                    model_out = forward_spatial(
                        model, head_vectors, tail_vectors, texts,
                        loss_type=loss_type, tokenizer=None
                    )

                    for f in ("logit_scale", "logit_bias"):
                        model_out.pop(f, None)

                    for key, val in model_out.items():
                        if key in accum_features:
                            accum_features[key].append(val)
                        else:
                            accum_features[key] = [val]

            if ((i + 1) % args.accum_freq) > 0:
                continue

            optimizer.zero_grad()
            for j in range(args.accum_freq):
                with autocast():
                    model_out = forward_spatial(
                        model, head_vectors, tail_vectors, texts,
                        loss_type=loss_type, tokenizer=None
                    )

                    inputs = {}
                    for key, val in accum_features.items():
                        accumulated = accum_features[key]
                        inputs[key] = torch.cat(
                            accumulated[:j] + [model_out[key]] + accumulated[j + 1:]
                        )

                    logit_scale = model_out.pop("logit_scale")
                    inputs_no_accum = {"logit_scale": logit_scale}

                    losses = loss(**inputs, **inputs_no_accum, output_dict=True)
                    total_loss = sum(losses.values())
                    losses["loss"] = total_loss

                backward(total_loss, scaler)

        # ============ 优化器步骤 ============
        if scaler is not None:
            if args.horovod:
                optimizer.synchronize()
                scaler.unscale_(optimizer)
                if args.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                with optimizer.skip_synchronize():
                    scaler.step(optimizer)
            else:
                if args.grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                scaler.step(optimizer)
            scaler.update()
        else:
            if args.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
            optimizer.step()

        # reset gradient accum
        if args.accum_freq > 1:
            accum_features = {}

        # clamp logit scale
        with torch.no_grad():
            unwrap_model(model).logit_scale.clamp_(0, math.log(100))

        batch_time_m.update(time.time() - end)
        end = time.time()
        batch_count = i_accum + 1

        if is_master(args) and (i_accum % args.log_every_n_steps == 0 or batch_count == num_batches_per_epoch):
            batch_size = head_vectors.shape[0]
            num_samples = batch_count * batch_size * args.accum_freq * args.world_size
            samples_per_epoch = dataloader.num_samples
            percent_complete = 100.0 * batch_count / num_batches_per_epoch

            for key, val in losses.items():
                if key not in losses_m:
                    losses_m[key] = AverageMeter()
                losses_m[key].update(val.item(), batch_size)

            logit_scale_scalar = logit_scale.item()
            loss_log = " ".join(
                f"{loss_name.capitalize()}: {loss_m.val:#.5g} ({loss_m.avg:#.5g})"
                for loss_name, loss_m in losses_m.items()
            )
            samples_per_second = args.accum_freq * args.batch_size * args.world_size / batch_time_m.val

            logging.info(
                f"Train Epoch: {epoch} [{num_samples:>{sample_digits}}/{samples_per_epoch} ({percent_complete:.0f}%)] "
                f"Data (t): {data_time_m.avg:.3f} "
                f"Batch (t): {batch_time_m.avg:.3f}, {samples_per_second:#g}/s "
                f"LR: {optimizer.param_groups[0]['lr']:5f} "
                f"Logit Scale: {logit_scale_scalar:.3f} " + loss_log
            )

            log_data = {
                "data_time": data_time_m.val,
                "batch_time": batch_time_m.val,
                "samples_per_second": samples_per_second,
                "scale": logit_scale_scalar,
                "lr": optimizer.param_groups[0]["lr"]
            }
            log_data.update({name: val.val for name, val in losses_m.items()})
            log_data = {"train/" + name: val for name, val in log_data.items()}

            if tb_writer is not None:
                for name, val in log_data.items():
                    tb_writer.add_scalar(name, val, step)

            if args.wandb:
                log_data['step'] = step
                wandb.log(log_data, step=step)

            batch_time_m.reset()
            data_time_m.reset()


def forward_spatial(model, head_vectors, tail_vectors, texts, loss_type="vector_triplet", tokenizer=None):
    """
    使用预计算向量对进行前向传播

    替代图像编码器的输出，计算关系向量（头->尾）并与文本特征对比

    Args:
        model: CLIP 模型
        head_vectors: (B, D) 头实体向量
        tail_vectors: (B, D) 尾实体向量
        texts: tokenized text
        loss_type:
            - "vector_triplet": 尾-头差值向量作为 image_features
            - "text_vector": 文本与向量分别对比
    """
    # 获取文本特征
    text_features = model.encode_text(texts)

    # 归一化文本特征
    text_features = F.normalize(text_features, dim=-1)

    if loss_type == "vector_triplet":
        # 计算关系向量：tail - head（表示从头到尾的变换）
        relation_vectors = tail_vectors - head_vectors

        # 归一化关系向量
        relation_vectors = F.normalize(relation_vectors, dim=-1)

        # 投影到与文本相同的维度
        # 假设模型有 visual.proj 或类似的投影层
        # 如果 head/tail 向量维度与 embed_dim 不同，需要投影
        embed_dim = text_features.shape[-1]
        if relation_vectors.shape[-1] != embed_dim:
            # 需要通过一个投影层
            # 这里简化处理，假设 relation_vectors 维度已经是 embed_dim
            pass

        image_features = relation_vectors

    elif loss_type == "multimodal":
        # 拼接头尾向量作为 image_features
        image_features = torch.cat([head_vectors, tail_vectors], dim=-1)

        # 投影到与文本特征相同的维度
        embed_dim = text_features.shape[-1]
        if image_features.shape[-1] != embed_dim:
            # 简单投影（可以用可学习的投影层替代）
            proj = torch.nn.Linear(image_features.shape[-1], embed_dim, device=image_features.device)
            image_features = proj(image_features)

        image_features = F.normalize(image_features, dim=-1)

    else:
        # 默认：使用尾向量作为 image_features
        image_features = F.normalize(tail_vectors, dim=-1)

    # 获取 logit scale
    logit_scale = model.logit_scale()

    return {
        "image_features": image_features,
        "text_features": text_features,
        "logit_scale": logit_scale,
    }


def backward(total_loss, scaler):
    if scaler is not None:
        scaler.scale(total_loss).backward()
    else:
        total_loss.backward()


def unwrap_model(model):
    if hasattr(model, 'module'):
        return model.module
    return model


def evaluate_spatial(model, data, epoch, args, tb_writer=None, tokenizer=None, loss_type="vector_triplet"):
    """评估模型（使用预计算向量对）"""
    metrics = {}
    if not is_master(args):
        return metrics

    device = torch.device(args.device)
    autocast = get_autocast(args.precision, device_type=device.type)
    input_dtype = get_input_dtype(args.precision)

    model.eval()

    if 'val' in data and (args.val_frequency and ((epoch % args.val_frequency) == 0 or epoch == args.epochs)):
        if args.distributed:
            model = model.module

        dataloader = data['val'].dataloader
        num_samples = 0
        samples_per_val = dataloader.num_samples

        cumulative_loss = 0.0
        all_image_features, all_text_features = [], []

        with torch.inference_mode():
            for i, batch in enumerate(dataloader):
                head_vectors, tail_vectors, texts, relation_idx, relation_text = batch

                head_vectors = head_vectors.to(device=device, dtype=input_dtype, non_blocking=True)
                tail_vectors = tail_vectors.to(device=device, dtype=input_dtype, non_blocking=True)
                texts = texts.to(device=device, non_blocking=True)

                with autocast():
                    model_out = forward_spatial(
                        model, head_vectors, tail_vectors, texts,
                        loss_type=loss_type, tokenizer=tokenizer
                    )

                    image_features = model_out["image_features"]
                    text_features = model_out["text_features"]
                    logit_scale = model_out["logit_scale"]

                    all_image_features.append(image_features.cpu())
                    all_text_features.append(text_features.cpu())

                    logit_scale = logit_scale.mean()
                    logits_per_image = logit_scale * image_features @ text_features.t()
                    logits_per_text = logits_per_image.t()

                    batch_size = head_vectors.shape[0]
                    labels = torch.arange(batch_size, device=device).long()
                    total_loss = (
                        F.cross_entropy(logits_per_image, labels) +
                        F.cross_entropy(logits_per_text, labels)
                    ) / 2

                cumulative_loss += total_loss * batch_size
                num_samples += batch_size

                if is_master(args) and (i % 100) == 0:
                    logging.info(
                        f"Eval Epoch: {epoch} [{num_samples} / {samples_per_val}]\t"
                        f"Clip Loss: {cumulative_loss / num_samples:.6f}"
                    )

            image_features_cat = torch.cat(all_image_features)
            text_features_cat = torch.cat(all_text_features)

            val_metrics = get_clip_metrics(
                image_features=image_features_cat,
                text_features=text_features_cat,
                logit_scale=logit_scale.cpu(),
            )

            loss = cumulative_loss / num_samples
            metrics.update({
                **val_metrics,
                "clip_val_loss": loss.item(),
                "epoch": epoch,
                "num_samples": num_samples
            })

    if not metrics:
        return metrics

    logging.info(
        f"Eval Epoch: {epoch} " +
        "\t".join([f"{k}: {round(v, 4):.4f}" for k, v in metrics.items()])
    )

    log_data = {"val/" + name: val for name, val in metrics.items()}

    if args.save_logs:
        if tb_writer is not None:
            for name, val in log_data.items():
                tb_writer.add_scalar(name, val, epoch)

        with open(os.path.join(args.checkpoint_path, "results.jsonl"), "a+") as f:
            f.write(json.dumps(metrics) + "\n")

    if args.wandb:
        assert wandb is not None, 'Please install wandb.'
        if 'train' in data:
            dataloader = data['train'].dataloader
            num_batches_per_epoch = dataloader.num_batches // args.accum_freq
            step = num_batches_per_epoch * epoch
        else:
            step = None
        log_data['epoch'] = epoch
        wandb.log(log_data, step=step)

    return metrics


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
        metrics[f"{name}_median_rank"] = np.floor(np.median(preds)) + 1
        for k in [1, 5, 10]:
            metrics[f"{name}_R@{k}"] = np.mean(preds < k)

    return metrics
