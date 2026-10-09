import collections
import glob
import os
import random
import shutil

os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get(
    'REGULARFLOW_CUDA_VISIBLE_DEVICES',
    os.environ.get('CUDA_VISIBLE_DEVICES', '0'),
)

import ml_collections
import numpy as np
import torch
from torch.cuda.amp import GradScaler
from absl import app, flags
from absl import logging as absl_logging
from ml_collections import config_flags
from peft.utils.save_and_load import set_peft_model_state_dict
from tqdm.auto import tqdm

import modeling.autoencoder
import utils
from datasets import Image2IDataFactory
from diffusion.flow_matching_loss_paper_gb import (
    build_paper_flow_matcher,
    load_matching_state_dict,
)

try:
    import swanlab
except ImportError:  # Experiment tracking is optional; training runs without it.
    swanlab = None

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file('config', None, 'Training configuration.', lock_config=False)
flags.mark_flags_as_required(['config'])
flags.DEFINE_string('workdir', None, 'Work unit directory.')


def log_metrics(payload, step):
    """Forward metrics to swanlab when the tracker is installed."""
    if swanlab is not None:
        swanlab.log(payload, step=step)


def _load_matching_state_dict(module, state_dict):
    return load_matching_state_dict(module, state_dict)


def _sync_scheduler_to_step(lr_scheduler, step: int):
    if hasattr(lr_scheduler, 'last_epoch'):
        lr_scheduler.last_epoch = max(step - 1, -1)


def _capture_rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(rng_state):
    if not rng_state:
        return
    random.setstate(rng_state['python'])
    np.random.set_state(rng_state['numpy'])
    torch.set_rng_state(torch.as_tensor(rng_state['torch'], dtype=torch.uint8, device='cpu'))
    if torch.cuda.is_available() and rng_state.get('cuda') is not None:
        cuda_states = [
            torch.as_tensor(state, dtype=torch.uint8, device='cpu')
            for state in rng_state['cuda']
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def _load_torch_state(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _checkpoint_is_complete(ckpt_dir):
    required = (
        os.path.join(ckpt_dir, 'training_state.pt'),
        os.path.join(ckpt_dir, 'lora_main', 'adapter_model.bin'),
        os.path.join(ckpt_dir, 'lora_ema', 'adapter_model.bin'),
    )
    return all(os.path.isfile(path) for path in required)


def _find_resume_checkpoint(ckpt_root):
    candidates = [os.path.join(ckpt_root, 'latest')]
    candidates.extend(reversed(sorted(glob.glob(os.path.join(ckpt_root, '[0-9]' * 7)))))
    candidates.append(os.path.join(ckpt_root, 'final'))
    for candidate in candidates:
        if _checkpoint_is_complete(candidate):
            return candidate
        if os.path.isdir(candidate):
            absl_logging.warning(f'Skipping incomplete checkpoint directory: {candidate}')
    return None


def _save_training_state(save_dir, train_state, flow_matcher, scaler, config):
    os.makedirs(save_dir, exist_ok=True)
    train_state.nnet.save_pretrained(os.path.join(save_dir, 'lora_main'))
    train_state.nnet_ema.save_pretrained(os.path.join(save_dir, 'lora_ema'))
    training_state = {
        'step': train_state.step,
        'optimizer': train_state.optimizer.state_dict(),
        'lr_scheduler': train_state.lr_scheduler.state_dict(),
        'scaler': scaler.state_dict(),
        'x_embedder': train_state.nnet.flow_model.x_embedder.modules_to_save['default'].state_dict(),
        'x_embedder_ema': train_state.nnet_ema.flow_model.x_embedder.modules_to_save['default'].state_dict(),
        'flow_matcher': flow_matcher.state_dict(),
        'rng_state': _capture_rng_state(),
        'seed': int(config.seed),
        'experiment_variant': 'regularflow',
        'sigma_noise': float(config.train.get('sigma_noise', 2.0)),
    }
    torch.save(training_state, os.path.join(save_dir, 'training_state.pt'))


def _summarize_nonfinite_grads(modules, max_items=8):
    bad_items = []
    for module_name, module in modules:
        for param_name, param in module.named_parameters():
            grad = param.grad
            if grad is None:
                continue
            finite_mask = torch.isfinite(grad)
            if not finite_mask.all():
                bad_count = int((~finite_mask).sum().item())
                bad_items.append(f'{module_name}.{param_name}({bad_count})')
                if len(bad_items) >= max_items:
                    return '; '.join(bad_items)
    return '; '.join(bad_items) if bad_items else 'none'


def _load_peft_adapter(model, adapter_path, device, label):
    if not os.path.isfile(adapter_path):
        raise FileNotFoundError(f'Missing {label} adapter checkpoint: {adapter_path}')
    adapter_weights = _load_torch_state(adapter_path, device)
    incompatible = set_peft_model_state_dict(model, adapter_weights, adapter_name='default')
    unexpected = list(getattr(incompatible, 'unexpected_keys', ()))
    if unexpected:
        raise RuntimeError(
            f'{label} adapter has unexpected keys after PEFT remapping: {unexpected[:8]}'
        )
    absl_logging.info(f'Restored {len(adapter_weights)} tensors from {label}: {adapter_path}')


def _maybe_load_lora_adapters(train_state, ckpt_dir, device):
    _load_peft_adapter(
        train_state.nnet,
        os.path.join(ckpt_dir, 'lora_main', 'adapter_model.bin'),
        device,
        'LoRA main',
    )
    _load_peft_adapter(
        train_state.nnet_ema,
        os.path.join(ckpt_dir, 'lora_ema', 'adapter_model.bin'),
        device,
        'LoRA EMA',
    )


def _maybe_resume_training_state(config, train_state, flow_matcher, scaler, device):
    latest_ckpt_dir = _find_resume_checkpoint(config.ckpt_root)
    if latest_ckpt_dir is None:
        absl_logging.info('No checkpoint found, starting from scratch.')
        return None

    absl_logging.info(f'Found latest checkpoint: {latest_ckpt_dir}')
    state_path = os.path.join(latest_ckpt_dir, 'training_state.pt')
    state = _load_torch_state(state_path, device)
    saved_seed = state.get('seed')
    saved_variant = state.get('experiment_variant')
    saved_sigma_noise = state.get('sigma_noise')
    if saved_seed is not None and int(saved_seed) != int(config.seed):
        raise RuntimeError(f'Checkpoint seed {saved_seed} does not match requested seed {config.seed}.')
    if saved_variant is not None and str(saved_variant) != 'regularflow':
        raise RuntimeError(
            f'Checkpoint variant {saved_variant} does not match requested variant regularflow.'
        )
    requested_sigma_noise = float(config.train.get('sigma_noise', 2.0))
    if saved_sigma_noise is not None and float(saved_sigma_noise) != requested_sigma_noise:
        raise RuntimeError(
            f'Checkpoint sigma_noise {saved_sigma_noise} does not match requested '
            f'sigma_noise {requested_sigma_noise}.'
        )

    train_state.step = int(state.get('step', 0))
    _maybe_load_lora_adapters(train_state, latest_ckpt_dir, device)

    if 'x_embedder' in state:
        absl_logging.info('Loading fully fine-tuned x_embedder weights from checkpoint.')
        train_state.nnet.flow_model.x_embedder.modules_to_save['default'].load_state_dict(state['x_embedder'])
    else:
        raise KeyError("Checkpoint does not contain 'x_embedder' weights.")
    ema_embedder_state = state.get('x_embedder_ema', state['x_embedder'])
    train_state.nnet_ema.flow_model.x_embedder.modules_to_save['default'].load_state_dict(ema_embedder_state)

    if config.train.get('resume_full_state', True):
        try:
            if 'flow_matcher' in state:
                matched, _, _ = _load_matching_state_dict(flow_matcher, state['flow_matcher'])
                absl_logging.info(f'Restored {matched} matching auxiliary tensors from checkpoint.')
            train_state.optimizer.load_state_dict(state['optimizer'])
            train_state.lr_scheduler.load_state_dict(state['lr_scheduler'])
            if 'scaler' in state:
                scaler.load_state_dict(state['scaler'])
            _restore_rng_state(state.get('rng_state'))
            absl_logging.info('Optimizer, scheduler, AMP scaler and RNG state restored from checkpoint.')
        except Exception as exc:
            raise RuntimeError(f'Failed to restore the full training state: {exc}') from exc
    else:
        absl_logging.info(
            'resume_full_state=False, so optimizer/scheduler/auxiliary head state is reset. '
            'LoRA adapters and x_embedder weights will still be restored.'
        )
        _sync_scheduler_to_step(train_state.lr_scheduler, train_state.step)

    return latest_ckpt_dir


def _maybe_load_pretrained_weights(config, train_state, device):
    pretrained_ckpt_path = config.train.get('pretrained_ckpt_path')
    if not pretrained_ckpt_path:
        raise ValueError('train.pretrained_ckpt_path must be configured.')

    absl_logging.info(f'Attempting to load pre-trained weights from: {pretrained_ckpt_path}')
    if not os.path.exists(pretrained_ckpt_path):
        raise FileNotFoundError(f'Pre-trained checkpoint not found at: {pretrained_ckpt_path}')

    try:
        pre_weights = _load_torch_state(pretrained_ckpt_path, 'cpu')
        if 'state_dict' in pre_weights:
            pre_weights = pre_weights['state_dict']
        elif 'model' in pre_weights:
            pre_weights = pre_weights['model']
        elif 'nnet' in pre_weights:
            pre_weights = pre_weights['nnet']

        new_state_dict = collections.OrderedDict()
        shared_prefixes = ['x_embedder.', 't_embedder.', 'y_embedder.', 'blocks.', 'final_layer.']
        transferred_count = 0
        original_x_embedder_weight = None
        original_x_embedder_bias = None

        for key, value in pre_weights.items():
            if key == 'x_embedder.proj.weight':
                original_x_embedder_weight = value
                continue
            if key == 'x_embedder.proj.bias':
                original_x_embedder_bias = value
                continue

            is_shared = key == 'pos_embed'
            if not is_shared:
                for prefix in shared_prefixes:
                    if key.startswith(prefix):
                        is_shared = True
                        break
            if is_shared:
                new_state_dict[f'flow_model.{key}'] = value
                transferred_count += 1

        if original_x_embedder_weight is not None:
            absl_logging.info('Found original x_embedder weights. Proceeding with adaptation for DVI.')
            current_embedder = train_state.nnet.flow_model.x_embedder.modules_to_save['default']
            current_embedder_ema = train_state.nnet_ema.flow_model.x_embedder.modules_to_save['default']
            new_weight = current_embedder.proj.weight.data.clone()
            in_channels_orig = original_x_embedder_weight.shape[1]
            new_weight[:, :in_channels_orig, :, :] = original_x_embedder_weight

            init_strategy = config.train.get('dvi_init_strategy', 'zero')
            if init_strategy == 'random':
                torch.nn.init.kaiming_normal_(new_weight[:, in_channels_orig:, :, :])
                absl_logging.info('DVI Ablation: Initialized new channels with Random (Kaiming Normal).')
            elif init_strategy == 'copy':
                in_total = new_weight.shape[1]
                for j in range(in_channels_orig, in_total):
                    new_weight[:, j, :, :] = original_x_embedder_weight[:, j % in_channels_orig, :, :]
                absl_logging.info('DVI Ablation: Initialized new channels by Copying original weights.')
            else:
                new_weight[:, in_channels_orig:, :, :].zero_()
                absl_logging.info('DVI Ablation: Initialized new channels with Zeros.')

            new_state_dict['flow_model.x_embedder.modules_to_save.default.proj.weight'] = new_weight
            if original_x_embedder_bias is not None:
                new_state_dict['flow_model.x_embedder.modules_to_save.default.proj.bias'] = original_x_embedder_bias
            transferred_count += 1

            current_embedder_ema.proj.weight.data.copy_(new_weight)
            if original_x_embedder_bias is not None:
                current_embedder_ema.proj.bias.data.copy_(original_x_embedder_bias)

        train_state.nnet.base_model.model.load_state_dict(new_state_dict, strict=False)
        train_state.nnet_ema.base_model.model.load_state_dict(new_state_dict, strict=False)
        absl_logging.info(f'Pre-trained weights loaded successfully. Transferred {transferred_count} tensors.')
    except Exception as exc:
        raise RuntimeError(f'Failed to load and remap pre-trained weights: {exc}') from exc


def train(config: ml_collections.ConfigDict):
    if swanlab is not None:
        run = swanlab.init(
            project=config.get('swanlab_project', 'RegularFlow'),
            experiment_name=config.get('swanlab_experiment', 'regularflow_deepglobe'),
            description=config.get(
                'swanlab_description',
                'RegularFlow training with global-plus-boundary auxiliary supervision',
            ),
            config={
                'lr': config.optimizer.lr,
                'steps': config.train.n_steps,
                'lora_r': config.lora.r,
                'lora_alpha': config.lora.lora_alpha,
                'lora_dropout': config.lora.lora_dropout,
                'seed': int(config.seed),
                'mask_loss_weight': config.train.get('mask_loss_weight', None),
                'boundary_loss_weight': config.train.get('boundary_loss_weight', 0.20),
                'aux_layer_idx': config.train.get('aux_layer_idx', 7),
            },
        )
        del run

    if config.get('benchmark', False):
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    config.mixed_precision = 'fp16' if torch.cuda.is_available() else 'no'
    config = ml_collections.FrozenConfigDict(config)

    os.makedirs(config.ckpt_root, exist_ok=True)
    os.makedirs(config.sample_dir, exist_ok=True)
    utils.set_logger(log_level='info', fname=os.path.join(config.workdir, 'output.log'))
    absl_logging.info(config)
    absl_logging.info(f'Process using device: {device}')

    data_factory = Image2IDataFactory(config)
    train_loader = data_factory.create_train_dataloader(use_preprocessed=config.use_preprocessed)
    absl_logging.info('Train data loader created. Validation is disabled for this gb run.')

    train_state = utils.initialize_train_state(config, device, layers_to_fully_train=['flow_model.x_embedder'])
    flow_matcher = build_paper_flow_matcher(config, train_state.nnet, device)

    extra_params = [p for p in flow_matcher.parameters() if p.requires_grad]
    if extra_params:
        train_state.optimizer.add_param_group({
            'params': extra_params,
            'lr': config.train.get('aux_lr', config.optimizer.lr * 0.5),
            'weight_decay': config.train.get('aux_weight_decay', config.optimizer.weight_decay),
        })
        train_state.lr_scheduler = utils.get_lr_scheduler(train_state.optimizer, **config.lr_scheduler)

    scaler = GradScaler(
        init_scale=float(config.train.get('amp_init_scale', 1024.0)),
        growth_interval=int(config.train.get('amp_growth_interval', 2000)),
        backoff_factor=float(config.train.get('amp_backoff_factor', 0.5)),
        enabled=torch.cuda.is_available(),
    )

    # The frozen DiT base is not stored in adapter checkpoints, so restore it first.
    _maybe_load_pretrained_weights(config, train_state, device)
    _maybe_resume_training_state(config, train_state, flow_matcher, scaler, device)

    nnet = train_state.nnet
    optimizer = train_state.optimizer
    lr_scheduler = train_state.lr_scheduler
    absl_logging.info('Model and optimizer prepared for RegularFlow fine-tuning.')

    autoencoder = modeling.autoencoder.get_model(**config.autoencoder)
    autoencoder.to(device)
    autoencoder.eval()
    absl_logging.info('VAE and global-plus-boundary flow matcher initialized.')

    consecutive_skips = 0
    max_consecutive_skips = int(config.train.get('max_consecutive_skips', 20))

    def encode(_batch):
        with torch.no_grad():
            return autoencoder.encode(_batch)

    def get_data_generator(loader):
        while True:
            for data in loader:
                yield data

    data_generator = get_data_generator(train_loader)

    def train_step(_batch):
        optimizer.zero_grad(set_to_none=True)
        scale_before = float(scaler.get_scale()) if scaler.is_enabled() else 1.0

        if config.get('use_preprocessed', False):
            source_latent = autoencoder.sample(_batch['source_latent'])
            target_latent = autoencoder.sample(_batch['target_latent'])
        else:
            source_latent = encode(_batch['source_images'])
            target_latent = encode(_batch['target_images'])

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            loss, loss_dict = flow_matcher(
                nnet=nnet,
                source_latent=source_latent,
                target_latent=target_latent,
                target_mask=_batch['target_masks'],
                autoencoder=autoencoder,
                all_config=config,
                global_step=train_state.step,
            )

        metrics = {'loss': float(loss.detach()), 'scaler_scale_before': scale_before}
        for key, val in loss_dict.items():
            metrics[key] = float(val.detach().mean())

        if not torch.isfinite(loss):
            metrics['skipped_step'] = 1.0
            absl_logging.warning(
                f'Non-finite loss detected at step {train_state.step}. '
                f'Skipping optimizer update. Metrics: {metrics}'
            )
            return metrics

        scaler.scale(loss).backward()
        grad_clip = float(config.train.get('grad_clip', 1.0))
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(nnet.parameters()) + list(flow_matcher.parameters()),
                grad_clip,
            )
            metrics['grad_norm'] = float(grad_norm)
            if not torch.isfinite(grad_norm):
                metrics['nonfinite_grad_params'] = _summarize_nonfinite_grads([
                    ('nnet', nnet),
                    ('flow_matcher', flow_matcher),
                ])
                scaler.step(optimizer)
                scaler.update()
                metrics['scaler_scale_after'] = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
                optimizer.zero_grad(set_to_none=True)
                metrics['skipped_step'] = 1.0
                absl_logging.warning(
                    f'Non-finite grad norm detected at step {train_state.step}. '
                    f'Skipping optimizer update. Metrics: {metrics}'
                )
                return metrics

        scaler.step(optimizer)
        scaler.update()
        lr_scheduler.step()
        train_state.ema_update(config.train.ema_rate)
        train_state.step += 1

        metrics['lr'] = optimizer.param_groups[0]['lr']
        metrics['scaler_scale_after'] = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
        metrics['skipped_step'] = 0.0
        return metrics

    absl_logging.info(f'Start training from step {train_state.step}...')
    pbar = tqdm(initial=train_state.step, total=config.train.n_steps)

    while train_state.step < config.train.n_steps:
        nnet.train()
        flow_matcher.train()

        batch = next(data_generator)
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)

        metrics = train_step(batch)
        if metrics.get('skipped_step', 0.0) > 0:
            consecutive_skips += 1
            log_metrics({'train/skipped_step': metrics['skipped_step']}, step=train_state.step)
            if 'scaler_scale_after' in metrics:
                log_metrics({'train/scaler_scale_after': metrics['scaler_scale_after']}, step=train_state.step)
            if consecutive_skips >= max_consecutive_skips:
                raise RuntimeError(
                    f'Exceeded {max_consecutive_skips} consecutive skipped updates at step {train_state.step}. '
                    f'Last metrics: {metrics}'
                )
            continue

        consecutive_skips = 0
        pbar.update(1)

        if train_state.step % config.train.log_interval == 0:
            desc = f"Step: {train_state.step} | Loss: {metrics['loss']:.4f}"
            if 'loss_diff' in metrics:
                desc += f" | Diff: {metrics['loss_diff']:.4f}"
            if 'loss_spatial_aux' in metrics:
                desc += f" | Global: {metrics['loss_spatial_aux']:.4f}"
            if 'loss_spatial_boundary' in metrics:
                desc += f" | Boundary: {metrics['loss_spatial_boundary']:.4f}"
            if 'grad_norm' in metrics:
                desc += f" | Grad: {metrics['grad_norm']:.4f}"
            if 'scaler_scale_after' in metrics:
                desc += f" | Scale: {metrics['scaler_scale_after']:.1f}"
            if 'lr' in metrics:
                desc += f" | LR: {metrics['lr']:.6f}"
            pbar.set_description(desc)

            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    log_metrics({f'train/{key}': value}, step=train_state.step)
            absl_logging.info(' | '.join([f'{key}: {value}' for key, value in metrics.items()]))

        if train_state.step % config.train.save_interval == 0:
            periodic_save_dir = os.path.join(config.ckpt_root, f'{train_state.step:07d}')
            _save_training_state(periodic_save_dir, train_state, flow_matcher, scaler, config)
            absl_logging.info(f'Saved periodic checkpoint to {periodic_save_dir}')

            if config.train.get('max_checkpoints_to_keep', -1) > 0:
                all_ckpts = sorted(glob.glob(os.path.join(config.ckpt_root, '[0-9]' * 7)))
                if len(all_ckpts) > config.train.max_checkpoints_to_keep:
                    for ckpt in all_ckpts[:-config.train.max_checkpoints_to_keep]:
                        absl_logging.info(f'Removing old checkpoint {ckpt}')
                        shutil.rmtree(ckpt)

    pbar.close()
    final_save_path = os.path.join(config.ckpt_root, 'final')
    _save_training_state(final_save_path, train_state, flow_matcher, scaler, config)
    absl_logging.info('Training completed!')


def main(argv):
    del argv
    config = FLAGS.config
    if FLAGS.workdir:
        config.workdir = FLAGS.workdir
        config.ckpt_root = os.path.join(config.workdir, 'checkpoints')
        config.sample_dir = os.path.join(config.workdir, 'samples')
    train(config)


if __name__ == '__main__':
    app.run(main)
