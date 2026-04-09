import copy
import glob
import logging
import os
import re
import subprocess
import sys
import random
from datetime import datetime
from functools import partial

import numpy as np
import torch
from torch import optim

try:
    import wandb
except ImportError:
    wandb = None

try:
    import torch.utils.tensorboard as tensorboard
except ImportError:
    tensorboard = None

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

from open_clip import create_model_and_transforms, trace_model, get_tokenizer, create_loss
from open_clip_train.data import get_data
from open_clip_train.distributed import is_master, init_distributed_device, broadcast_object
from open_clip_train.logger import setup_logging
from open_clip_train.params import parse_args
from open_clip_train.scheduler import cosine_lr, const_lr, const_lr_cooldown
from open_clip_train.train import train_one_epoch, evaluate
from open_clip_train.file_utils import pt_load, check_exists, start_sync_process, remote_sync


LATEST_CHECKPOINT_NAME = "epoch_latest.pt"


def random_seed(seed=42, rank=0):
    """设置随机种子以确保实验可复现性

    Args:
        seed: 基础随机种子
        rank: 当前进程的排名（用于分布式训练中为不同进程设置不同种子）
    """
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)


def natural_key(string_):
    """自然排序的键函数，用于按数字排序而非字符串排序

    参考: http://www.codinghorror.com/blog/archives/001018.html
    例如: 文件名 'epoch10.pt' 会在 'epoch2.pt' 之后，而非字典序的之前
    """
    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', string_.lower())]


def get_latest_checkpoint(path: str, remote : bool):
    """获取指定路径下最新的检查点文件

    Args:
        path: 检查点目录路径（本地或S3）
        remote: 是否为远程S3存储

    Returns:
        最新检查点的路径，若无检查点则返回None
    """
    # 注意：glob递归搜索，可以跨多个子文件夹找到检查点
    if remote:
        # 从S3获取检查点列表
        result = subprocess.run(["aws", "s3", "ls", path + "/"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(result)
        if result.returncode == 1:
            return None
        checkpoints = [os.path.join(path, x.split(' ')[-1]) for x in result.stdout.decode().split('\n')[:-1]]
    else:
        # 本地文件系统：递归查找所有.pt文件
        checkpoints = glob.glob(path + '**/*.pt', recursive=True)
    if checkpoints:
        # 使用自然排序（按数字而非字典序）排序，返回最后一个
        checkpoints = sorted(checkpoints, key=natural_key)
        return checkpoints[-1]
    return None


def main(args):
    """CLIP模型训练主函数

    完整的训练流程：
    1. 解析参数并初始化分布式环境
    2. 创建模型和数据预处理
    3. 设置优化器和学习率调度器
    4. 训练循环（每个epoch训练 + 评估）
    5. 保存检查点
    """
    args = parse_args(args)

    # ========== GPU/计算环境初始化 ==========
    if torch.cuda.is_available():
        # 启用TF32计算：Ampere GPU上比float16慢8%，但精度几乎与float32相同
        # 这是PyTorch 1.12之前的默认设置
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True  # 启用cudnn自动调优
        torch.backends.cudnn.deterministic = False  # 允许非确定性以提升性能

    # 完整初始化分布式设备环境（支持多GPU、多节点、Horovod）
    device = init_distributed_device(args)

    # ========== 实验名称生成 ==========
    # 如果未指定实验名称，则自动生成：日期-模型名-超参数
    if args.name is None:
        # sanitize model name for filesystem / uri use, easier if we don't use / in name as a rule?
        model_name_safe = args.model.replace('/', '-')
        date_str = datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
        if args.distributed:
            # sync date_str from master to all ranks
            date_str = broadcast_object(args, date_str)
        args.name = '-'.join([
            date_str,
            f"model_{model_name_safe}",
            f"lr_{args.lr}",
            f"b_{args.batch_size}",
            f"j_{args.workers}",
            f"p_{args.precision}",
        ])

    # ========== 检查点恢复（从最新检查点继续训练）==========
    resume_latest = args.resume == 'latest'
    log_base_path = os.path.join(args.logs, args.name)
    args.log_path = None

    # 创建日志目录并设置日志文件
    if is_master(args, local=args.log_local):
        os.makedirs(log_base_path, exist_ok=True)
        log_filename = f'out-{args.rank}' if args.log_local else 'out.log'
        args.log_path = os.path.join(log_base_path, log_filename)
        if os.path.exists(args.log_path) and not resume_latest:
            print(
                "Error. Experiment already exists. Use --name {} to specify a new experiment."
            )
            return -1

    # 设置日志级别和格式
    args.log_level = logging.DEBUG if args.debug else logging.INFO
    setup_logging(args.log_path, args.log_level)

    # ========== 监控工具配置（wandb / tensorboard）==========
    args.wandb = 'wandb' in args.report_to or 'all' in args.report_to
    args.tensorboard = 'tensorboard' in args.report_to or 'all' in args.report_to
    args.checkpoint_path = os.path.join(log_base_path, "checkpoints")

    # 创建tensorboard和检查点目录（仅主进程）
    if is_master(args):
        args.tensorboard_path = os.path.join(log_base_path, "tensorboard") if args.tensorboard else ''
        for dirname in [args.tensorboard_path, args.checkpoint_path]:
            if dirname:
                os.makedirs(dirname, exist_ok=True)
    else:
        args.tensorboard_path = ''

    if resume_latest:
        resume_from = None
        checkpoint_path = args.checkpoint_path
        # If using remote_sync, need to check the remote instead of the local checkpoints folder.
        if args.remote_sync is not None:
            checkpoint_path = os.path.join(args.remote_sync, args.name, "checkpoints")
            if args.save_most_recent:
                print('Error. Cannot use save-most-recent with remote_sync and resume latest.')
                return -1
            if args.remote_sync_protocol != 's3':
                print('Error. Sync protocol not supported when using resume latest.')
                return -1
        if is_master(args):
            # Checking for existing checkpoint via master rank only. It is possible for
            # different rank processes to see different files if a shared file-system is under
            # stress, however it's very difficult to fully work around such situations.
            if args.save_most_recent:
                # if --save-most-recent flag is set, look for latest at a fixed filename
                resume_from = os.path.join(checkpoint_path, LATEST_CHECKPOINT_NAME)
                if not os.path.exists(resume_from):
                    # If no latest checkpoint has been saved yet, don't try to resume
                    resume_from = None
            else:
                # 否则列出检查点目录，找到最新的检查点
                resume_from = get_latest_checkpoint(checkpoint_path, remote=args.remote_sync is not None)
            if resume_from:
                logging.info(f'Found latest resume checkpoint at {resume_from}.')
            else:
                logging.info(f'No latest resume checkpoint found in {checkpoint_path}.')
        # 分布式训练时，同步检查点路径到所有进程
        if args.distributed:
            resume_from = broadcast_object(args, resume_from)
        args.resume = resume_from

    # 复制代码库到日志目录（保存实验快照）
    if args.copy_codebase:
        copy_codebase(args)

    # ========== 启动远程同步进程（可选）==========
    # 将本地日志定期同步到远程S3
    remote_sync_process = None
    if is_master(args) and args.remote_sync is not None:
        # 首先测试同步是否正常工作
        result = remote_sync(
            os.path.join(args.logs, args.name),
            os.path.join(args.remote_sync, args.name),
            args.remote_sync_protocol
        )
        if result:
            logging.info('remote sync successful.')
        else:
            logging.info('Error: remote sync failed. Exiting.')
            return -1
        # 启动后台进程定期同步
        remote_sync_process = start_sync_process(
            args.remote_sync_frequency,
            os.path.join(args.logs, args.name),
            os.path.join(args.remote_sync, args.name),
            args.remote_sync_protocol
        )
        remote_sync_process.start()

    # 警告：FP16精度建议使用AMP混合精度
    if args.precision == 'fp16':
        logging.warning(
            'It is recommended to use AMP mixed-precision instead of FP16. '
            'FP16 support needs further verification and tuning, especially for train.')

    if args.horovod:
        logging.info(
            f'Running in horovod mode with multiple processes / nodes. Device: {args.device}.'
            f'Process (global: {args.rank}, local {args.local_rank}), total {args.world_size}.')
    elif args.distributed:
        logging.info(
            f'Running in distributed mode with multiple processes. Device: {args.device}.'
            f'Process (global: {args.rank}, local {args.local_rank}), total {args.world_size}.')
    else:
        logging.info(f'Running with a single process. Device {args.device}.')

    # ========== 蒸馏学习设置（可选）==========
    dist_model = None
    args.distill = args.distill_model is not None and args.distill_pretrained is not None
    if args.distill:
        # 注意：当前不支持梯度累积和CoCa模型的蒸馏
        assert args.accum_freq == 1, "蒸馏学习暂不支持梯度累积"
        assert 'coca' not in args.model.lower(), "蒸馏学习暂不支持CoCa模型"

    if isinstance(args.force_image_size, (tuple, list)) and len(args.force_image_size) == 1:
        # 只有一个图像尺寸时转为整数
        args.force_image_size = args.force_image_size[0]

    # 设置随机种子
    random_seed(args.seed, 0)

    # ========== 创建模型和图像/文本预处理 ==========
    model_kwargs = {}
    if args.siglip:
        # SigLIP使用不同的logit缩放初始化（与标准CLIP不同）
        model_kwargs['init_logit_scale'] = np.log(10)
        model_kwargs['init_logit_bias'] = -10

    # 创建CLIP模型、训练预处理、验证预处理
    model, preprocess_train, preprocess_val = create_model_and_transforms(
        args.model,
        args.pretrained,
        precision=args.precision,
        device=device,
        jit=args.torchscript,
        force_quick_gelu=args.force_quick_gelu,
        force_custom_text=args.force_custom_text,
        force_patch_dropout=args.force_patch_dropout,
        force_image_size=args.force_image_size,
        force_context_length=args.force_context_length,
        image_mean=args.image_mean,
        image_std=args.image_std,
        image_interpolation=args.image_interpolation,
        image_resize_mode=args.image_resize_mode,  # only effective for inference
        aug_cfg=args.aug_cfg,
        pretrained_image=args.pretrained_image,
        output_dict=True,
        cache_dir=args.cache_dir,
        **model_kwargs,
    )
    if args.distill:
        # 创建蒸馏教师模型（假设使用相同的tokenizer和transforms）
        dist_model, _, _ = create_model_and_transforms(
            args.distill_model,
            args.distill_pretrained,
            device=device,
            precision=args.precision,
            output_dict=True,
            cache_dir=args.cache_dir,
        )

    # ========== BitsAndBytes Int8量化（可选，实验性）==========
    if args.use_bnb_linear is not None:
        print('=> using a layer from bitsandbytes.\n'
              '   this is an experimental feature which requires two extra pip installs\n'
              '   pip install bitsandbytes triton'
              '   please make sure to use triton 2.0.0')
        import bitsandbytes as bnb
        from open_clip.utils import replace_linear
        print(f'=> replacing linear layers with {args.use_bnb_linear}')
        linear_replacement_cls = getattr(bnb.nn.triton_based_modules, args.use_bnb_linear)
        replace_linear(model, linear_replacement_cls)
        model = model.to(device)

    # 为每个进程设置不同种子
    random_seed(args.seed, args.rank)

    # TorchScript追踪（仅用于CPU推理优化）
    if args.trace:
        model = trace_model(model, batch_size=args.batch_size, device=device)

    # ========== 锁定模型部分参数（可选，用于LiT等方法）==========
    if args.lock_image:
        # 锁定图像塔，参考LiT方法 - https://arxiv.org/abs/2111.07991
        model.lock_image_tower(
            unlocked_groups=args.lock_image_unlocked_groups,
            freeze_bn_stats=args.lock_image_freeze_bn_stats)
    if args.lock_text:
        # 锁定文本塔
        model.lock_text_tower(
            unlocked_layers=args.lock_text_unlocked_layers,
            freeze_layer_norm=args.lock_text_freeze_layer_norm)

    # 梯度检查点（节省显存）
    if args.grad_checkpointing:
        model.set_grad_checkpointing()

    # 打印模型信息（仅主进程）
    if is_master(args):
        logging.info("Model:")
        logging.info(f"{str(model)}")
        logging.info("Params:")
        params_file = os.path.join(args.logs, args.name, "params.txt")
        with open(params_file, "w") as f:
            for name in sorted(vars(args)):
                val = getattr(args, name)
                logging.info(f"  {name}: {val}")
                f.write(f"{name}: {val}\n")

    # ========== 分布式训练包装 ==========
    if args.distributed and not args.horovod:
        # 批归一化同步（适用于多GPU同步统计量）
        if args.use_bn_sync:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        ddp_args = {}
        if args.ddp_static_graph:
            # 启用静态计算图优化（PyTorch 2.x新特性）
            ddp_args['static_graph'] = True
        # 使用DistributedDataParallel进行多GPU训练
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device], **ddp_args)

        # 蒸馏模型的分布式包装
        if args.distill:
            dist_model = torch.nn.parallel.DistributedDataParallel(dist_model, device_ids=[device], **ddp_args)

    # ========== 优化器和混合精度缩放器初始化 ==========
    optimizer = None
    scaler = None

    if args.train_data or args.dataset_type == "synthetic":
        assert not args.trace, 'Cannot train with traced model'

        # 选择优化器类型
        opt = getattr(args, 'opt', 'adamw').lower()
        if opt.startswith('timm/'):
            from timm.optim import create_optimizer_v2
            timm_opt = opt.split('timm/')[-1]
            opt_kwargs = {}
            assert (args.beta1 is None) == (args.beta2 is None), \
                'When using timm optimizer, BOTH beta1 and beta2 must be specified (or not specified).'
            if args.beta1 is not None:
                opt_kwargs['betas'] = (args.beta1, args.beta2)
            if args.momentum is not None:
                opt_kwargs['momentum'] = args.momentum
            optimizer = create_optimizer_v2(
                model,
                timm_opt,
                lr=args.lr,
                weight_decay=args.wd,
                eps=args.eps,
                **opt_kwargs,
            )
        else:
            # 标准优化器：根据模型名称使用默认参数
            # 区分需要权重衰减和不需要权重衰减的参数
            # bias、LayerNorm、1D参数、logit_scale 不需要权重衰减
            exclude = lambda n, p: p.ndim < 2 or "bn" in n or "ln" in n or "bias" in n or 'logit_scale' in n
            include = lambda n, p: not exclude(n, p)

            named_parameters = list(model.named_parameters())
            # 增益/偏置参数（不衰减）
            gain_or_bias_params = [p for n, p in named_parameters if exclude(n, p) and p.requires_grad]
            # 其他参数（衰减）
            rest_params = [p for n, p in named_parameters if include(n, p) and p.requires_grad]

            if opt == 'adamw':
                optimizer = optim.AdamW(
                    [
                        {"params": gain_or_bias_params, "weight_decay": 0.},  # 偏置和归一化层不衰减
                        {"params": rest_params, "weight_decay": args.wd},
                    ],
                    lr=args.lr,
                    betas=(args.beta1, args.beta2),
                    eps=args.eps,
                )
            else:
                assert False, f'Unknown optimizer {opt}'

        if is_master(args):
            defaults = copy.deepcopy(optimizer.defaults)
            defaults['weight_decay'] = args.wd
            defaults = ', '.join([f'{k}: {v}' for k, v in defaults.items()])
            logging.info(
                f'Created {type(optimizer).__name__} ({args.opt}) optimizer: {defaults}'
            )

        # Horovod分布式优化器
        if args.horovod:
            optimizer = hvd.DistributedOptimizer(optimizer, named_parameters=model.named_parameters())
            hvd.broadcast_parameters(model.state_dict(), root_rank=0)
            hvd.broadcast_optimizer_state(optimizer, root_rank=0)

        # ========== AMP混合精度GradScaler初始化 ==========
        scaler = None
        if args.precision == "amp":
            # PyTorch 2.0+使用torch.amp.GradScaler，旧版本使用torch.cuda.amp.GradScaler
            try:
                scaler = torch.amp.GradScaler(device=device)
            except (AttributeError, TypeError) as e:
                scaler = torch.cuda.amp.GradScaler()

    # ========== 恢复检查点（可选）==========
    start_epoch = 0
    if args.resume is not None:
        checkpoint = pt_load(args.resume, map_location='cpu')
        if 'epoch' in checkpoint:
            # 完整检查点：包含epoch、优化器状态、scaler状态
            start_epoch = checkpoint["epoch"]
            sd = checkpoint["state_dict"]
            # 移除'DDP'包装带来的'module.'前缀
            if not args.distributed and next(iter(sd.items()))[0].startswith('module'):
                sd = {k[len('module.'):]: v for k, v in sd.items()}
            model.load_state_dict(sd)
            if optimizer is not None:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if scaler is not None and 'scaler' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler'])
            logging.info(f"=> resuming checkpoint '{args.resume}' (epoch {start_epoch})")
        else:
            # 仅模型检查点：用于微调或评估
            model.load_state_dict(checkpoint)
            logging.info(f"=> loaded checkpoint '{args.resume}' (epoch {start_epoch})")

    # ========== 数据集和分词器初始化 ==========
    tokenizer = get_tokenizer(args.model, cache_dir=args.cache_dir, context_length=args.force_context_length)
    data = get_data(
        args,
        (preprocess_train, preprocess_val),
        epoch=start_epoch,
        tokenizer=tokenizer,
    )
    assert len(data), 'At least one train or eval dataset must be specified.'

    # ========== 学习率调度器创建 ==========
    scheduler = None
    if 'train' in data and optimizer is not None:
        # 计算总训练步数（考虑梯度累积）
        total_steps = (data["train"].dataloader.num_batches // args.accum_freq) * args.epochs
        if args.lr_scheduler == "cosine":
            # 余弦退火学习率
            scheduler = cosine_lr(optimizer, args.lr, args.warmup, total_steps)
        elif args.lr_scheduler == "const":
            # 常数学习率
            scheduler = const_lr(optimizer, args.lr, args.warmup, total_steps)
        elif args.lr_scheduler == "const-cooldown":
            # 常数学习率 + 冷却期
            assert args.epochs_cooldown is not None,\
                "Please specify the number of cooldown epochs for this lr schedule."
            cooldown_steps = (data["train"].dataloader.num_batches // args.accum_freq) * args.epochs_cooldown
            scheduler = const_lr_cooldown(
                optimizer, args.lr, args.warmup, total_steps,
                cooldown_steps, args.lr_cooldown_power, args.lr_cooldown_end)
        else:
            logging.error(
                f'Unknown scheduler, {args.lr_scheduler}. Available options are: cosine, const, const-cooldown.')
            exit(1)

    # ========== 确定是否需要保存日志（仅主进程）==========
    args.save_logs = args.logs and args.logs.lower() != 'none' and is_master(args)
    writer = None
    # TensorBoard日志记录器
    if args.save_logs and args.tensorboard:
        assert tensorboard is not None, "Please install tensorboard."
        writer = tensorboard.SummaryWriter(args.tensorboard_path)

    # ========== WandB日志初始化 ==========
    if args.wandb and is_master(args):
        assert wandb is not None, 'Please install wandb.'
        logging.debug('Starting wandb.')
        args.train_sz = data["train"].dataloader.num_samples
        if args.val_data is not None:
            args.val_sz = data["val"].dataloader.num_samples
        # 初始化wandb实验追踪
        wandb.init(
            project=args.wandb_project_name,
            name=args.name,
            id=args.name,
            notes=args.wandb_notes,
            tags=[],
            resume='auto' if args.resume == "latest" else None,
            config=vars(args),
        )
        if args.debug:
            wandb.watch(model, log='all')  # 记录模型梯度/参数
        wandb.save(params_file)  # 保存参数文件
        logging.debug('Finished loading wandb.')

    # PyTorch 2.0编译模型会在state_dict()的key前添加'_orig_mod.'前缀
    # 为保持兼容性，保存原始模型的state_dict()（不含前缀）
    original_model = model

    # PyTorch 2.0编译优化（可选，使用torch.compile加速）
    # 注意：编译 + 梯度检查点 + 分布式训练时，需要禁用DDP优化器
    if args.torchcompile:
        logging.info('Compiling model...')

        if args.grad_checkpointing and args.distributed:
            logging.info('Disabling DDP dynamo optimizer when grad checkpointing enabled.')
            torch._dynamo.config.optimize_ddp = False

        # 过滤torch.compile的冗长日志
        filter_prefixes = (
            "torch._dynamo",
            "torch._inductor",
            "torch._functorch",
            "torch._utils_internal",
            "torch.fx",
        )

        for name in logging.root.manager.loggerDict:
            if name.startswith(filter_prefixes):
                logging.getLogger(name).setLevel(logging.WARNING)

        model = torch.compile(original_model)

    # 仅评估模式（无训练数据）
    if 'train' not in data:
        # Int8量化模型转为推理模式
        if args.use_bnb_linear is not None:
            from open_clip.utils import convert_int8_model_to_inference_mode
            convert_int8_model_to_inference_mode(model)
        # 运行评估
        evaluate(model, data, start_epoch, args, tb_writer=writer, tokenizer=tokenizer)
        return

    # ========== 创建损失函数 ==========
    loss = create_loss(args)

    # ========== 训练循环 ==========
    for epoch in range(start_epoch, args.epochs):
        if is_master(args):
            logging.info(f'Start epoch {epoch}')

        # 训练一个epoch
        train_one_epoch(model, data, loss, epoch, optimizer, scaler, scheduler, dist_model, args, tb_writer=writer)
        completed_epoch = epoch + 1

        # ========== Epoch结束后评估 ==========
        if any(v in data for v in ('val', 'imagenet-val', 'imagenet-v2')):
            evaluate(model, data, completed_epoch, args, tb_writer=writer, tokenizer=tokenizer)
            # 同步所有进程，确保主进程完成评估后再继续
            if args.distributed:
                if args.horovod:
                    hvd.join()
                else:
                    torch.distributed.barrier()

        # ========== 保存检查点 ==========
        if args.save_logs:
            checkpoint_dict = {
                "epoch": completed_epoch,
                "name": args.name,
                "state_dict": original_model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            if scaler is not None:
                checkpoint_dict["scaler"] = scaler.state_dict()

            if completed_epoch == args.epochs or (
                args.save_frequency > 0 and (completed_epoch % args.save_frequency) == 0
            ):
                torch.save(
                    checkpoint_dict,
                    os.path.join(args.checkpoint_path, f"epoch_{completed_epoch}.pt"),
                )
            if args.delete_previous_checkpoint:
                previous_epoch = completed_epoch - args.save_frequency
                if previous_epoch > 0:
                    previous_checkpoint = os.path.join(args.checkpoint_path, f"epoch_{previous_epoch}.pt")
                    if os.path.exists(previous_checkpoint):
                        os.remove(previous_checkpoint)

            if args.save_most_recent:
                # 保存最新检查点到固定文件名（先写临时文件再原子替换，防止损坏）
                tmp_save_path = os.path.join(args.checkpoint_path, "tmp.pt")
                latest_save_path = os.path.join(args.checkpoint_path, LATEST_CHECKPOINT_NAME)
                torch.save(checkpoint_dict, tmp_save_path)
                os.replace(tmp_save_path, latest_save_path)

        # 检查点保存后同步所有进程
        if args.distributed:
            if args.horovod:
                hvd.join()
            else:
                torch.distributed.barrier()

    # 关闭wandb
    if args.wandb and is_master(args):
        wandb.finish()

    # 最终远程同步（将本地日志同步到远程S3）
    if remote_sync_process is not None:
        logging.info('Final remote sync.')
        remote_sync_process.terminate()
        result = remote_sync(
            os.path.join(args.logs, args.name), 
            os.path.join(args.remote_sync, args.name), 
            args.remote_sync_protocol
        )
        if result:
            logging.info('Final remote sync successful.')
        else:
            logging.info('Final remote sync failed.')
    

def copy_codebase(args):
    """将代码库复制到日志目录，保存实验的完整代码快照

    用于确保实验可复现：保存训练时的完整代码状态
    """
    from shutil import copytree, ignore_patterns
    new_code_path = os.path.join(args.logs, args.name, "code")
    if os.path.exists(new_code_path):
        print(
            f"Error. Experiment already exists at {new_code_path}. Use --name to specify a new experiment."
        )
        return -1
    print(f"Copying codebase to {new_code_path}")
    # 向上追溯到项目根目录
    current_code_path = os.path.realpath(__file__)
    for _ in range(3):
        current_code_path = os.path.dirname(current_code_path)
    # 排除日志、wandb等目录
    copytree(current_code_path, new_code_path, ignore=ignore_patterns('log', 'logs', 'wandb'))
    print("Done copying code.")
    return 1


if __name__ == "__main__":
    main(sys.argv[1:])
