import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialFeatureNorm(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        mean = x.mean(dim=(2, 3), keepdim=True)
        centered = x - mean
        var = centered.pow(2).mean(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        normalized = centered * torch.rsqrt(var)
        return torch.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)


class PaperInspiredFlowMatching(nn.Module):
    """
    Paper-inspired auxiliary supervision for road-mask generation.

    This gb variant uses:
    1. Global mask supervision on an intermediate spatial feature map.
    2. Boundary supervision on a dedicated boundary head.
    3. The same fp32 auxiliary path / bounded conditioning safeguards as the stable paper variant.
    """

    def __init__(
        self,
        feature_dim: int,
        sigma_min: float = 1e-5,
        sigma_max: float = 1.0,
        sigma_noise: float = 2.0,
        anchor_prob: float = 0.5,
        aux_layer_idx: int = 7,
        probe_hidden_dim: int = 128,
        aux_loss_weight: float = 0.10,
        mask_loss_weight: float = None,
        boundary_loss_weight: float = 0.20,
        boundary_kernel_size: int = 3,
        boundary_target_threshold: float = 0.05,
        time_weight_start: float = 0.90,
        time_weight_end: float = 1.25,
        time_weight_mode: str = 'low_t',
        use_spatial_norm: bool = True,
        max_time_cond_scale: float = 0.05,
        max_time_cond_shift: float = 0.05,
        feature_clip: float = 6.0,
        logit_clip: float = 20.0,
        aux_loss_cap: float = 4.0,
        aux_warmup_steps: int = 20000,
    ):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_noise = sigma_noise
        self.anchor_prob = anchor_prob

        self.aux_layer_idx = aux_layer_idx
        self.aux_loss_weight = aux_loss_weight
        self.mask_loss_weight = mask_loss_weight
        self.boundary_loss_weight = boundary_loss_weight
        self.boundary_kernel_size = int(max(3, boundary_kernel_size))
        if self.boundary_kernel_size % 2 == 0:
            self.boundary_kernel_size += 1
        self.boundary_target_threshold = boundary_target_threshold
        self.time_weight_start = time_weight_start
        self.time_weight_end = time_weight_end
        self.time_weight_mode = time_weight_mode
        self.max_time_cond_scale = max_time_cond_scale
        self.max_time_cond_shift = max_time_cond_shift
        self.feature_clip = feature_clip
        self.logit_clip = logit_clip
        self.aux_loss_cap = aux_loss_cap
        self.aux_warmup_steps = aux_warmup_steps

        self.spatial_norm = SpatialFeatureNorm() if use_spatial_norm else nn.Identity()
        self.time_conditioner = nn.Sequential(
            nn.Linear(1, probe_hidden_dim),
            nn.SiLU(),
            nn.Linear(probe_hidden_dim, feature_dim * 2),
        )
        self.probe_head = nn.Sequential(
            nn.Conv2d(feature_dim, probe_hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=probe_hidden_dim),
            nn.SiLU(),
            nn.Conv2d(probe_hidden_dim, probe_hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=probe_hidden_dim),
            nn.SiLU(),
            nn.Conv2d(probe_hidden_dim, 1, kernel_size=1),
        )
        self.boundary_head = nn.Sequential(
            nn.Conv2d(feature_dim, probe_hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=probe_hidden_dim),
            nn.SiLU(),
            nn.Conv2d(probe_hidden_dim, 1, kernel_size=1),
        )
        self._initialize_auxiliary_modules()

    def _initialize_auxiliary_modules(self):
        for module in self.probe_head.modules():
            if isinstance(module, nn.Conv2d):
                if module.out_channels == 1:
                # 最后一层输出层，权重初始化为 0，让初始 Logits 接近 0，BCE 初始在 0.69
                    nn.init.zeros_(module.weight)
                else:
                # 中间层正常 Kaiming
                    nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.time_conditioner[0].weight, std=0.02)
        nn.init.zeros_(self.time_conditioner[0].bias)
        nn.init.normal_(self.time_conditioner[2].weight, std=1e-3)
        nn.init.zeros_(self.time_conditioner[2].bias)

    def _full_precision_context(self, tensor: torch.Tensor):
        if tensor.is_cuda:
            return torch.cuda.amp.autocast(enabled=False)
        return contextlib.nullcontext()

    def _boundary_biased_sampler(self, x: torch.Tensor) -> torch.Tensor:
        """
        Sample the anchor-aware time schedule.

        With probability ``anchor_prob`` the exact source anchor ``t=0`` is
        selected. Otherwise, ``t`` is sampled uniformly from ``[0, 1)``.
        """
        bsz = x.shape[0]
        device = x.device

        if not 0.0 <= self.anchor_prob <= 1.0:
            raise ValueError(f"anchor_prob must be in [0, 1], got {self.anchor_prob}")

        anchor_mask = torch.rand(bsz, device=device) < self.anchor_prob
        uniform_t = torch.rand(bsz, device=device)
        return torch.where(anchor_mask, torch.zeros_like(uniform_t), uniform_t)

    def mos(self, err: torch.Tensor, start_dim: int = 1) -> torch.Tensor:
        return err.pow(2).flatten(start_dim=start_dim).mean(dim=-1)

    def expand_t(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_expanded = t
        while t_expanded.ndim < x.ndim:
            t_expanded = t_expanded.unsqueeze(-1)
        return t_expanded.expand_as(x)

    def psi(self, t: torch.Tensor, x: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        t_expanded = self.expand_t(t, x)
        mean_path = (1 - t_expanded) * x + t_expanded * x1
        noise = torch.randn_like(x)
        mask = self.expand_t((t > 0).float(), x)
        return mean_path + self.sigma_noise * mask * noise

    def Dt_psi(self, t: torch.Tensor, x: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        return x1 - x

    def _get_flow_model(self, nnet) -> nn.Module:
        if hasattr(nnet, 'flow_model'):
            return nnet.flow_model
        if hasattr(nnet, 'base_model') and hasattr(nnet.base_model, 'model'):
            base_model = nnet.base_model.model
            if hasattr(base_model, 'flow_model'):
                return base_model.flow_model
        raise AttributeError('Could not locate flow_model inside the network wrapper.')

    def _tokens_to_feature_map(self, tokens: torch.Tensor) -> torch.Tensor:
        bsz, num_tokens, channels = tokens.shape
        side = int(math.isqrt(num_tokens))
        if side * side != num_tokens:
            raise ValueError(f'Token count {num_tokens} is not a square grid.')
        return tokens.transpose(1, 2).reshape(bsz, channels, side, side)

    def _sanitize_feature_map(self, feat_map: torch.Tensor) -> torch.Tensor:
        feat_map = torch.nan_to_num(feat_map.float(), nan=0.0, posinf=self.feature_clip, neginf=-self.feature_clip)
        return feat_map.clamp(-self.feature_clip, self.feature_clip)

    def _apply_time_conditioning(self, feat_map: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cond = self.time_conditioner(t.float().unsqueeze(-1))
        scale, shift = cond.chunk(2, dim=1)
        scale = self.max_time_cond_scale * torch.tanh(scale)
        shift = self.max_time_cond_shift * torch.tanh(shift)
        scale = scale.unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        conditioned = feat_map * (1.0 + scale) + shift
        return self._sanitize_feature_map(conditioned)

    def _segmentation_loss_per_sample(self, logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-5) -> torch.Tensor:
        logits = logits.float().clamp(-self.logit_clip, self.logit_clip)
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        bce = bce.mean(dim=(1, 2, 3))

        pred = torch.sigmoid(logits).clamp(1e-4, 1.0 - 1e-4)
        intersection = (pred * target).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = 1.0 - (2.0 * intersection + smooth) / (union + smooth)

        total = bce + dice
        total = torch.nan_to_num(total, nan=self.aux_loss_cap, posinf=self.aux_loss_cap, neginf=0.0)
        return total.clamp(0.0, self.aux_loss_cap)

    def _mask_to_boundary_target(self, mask_tokens: torch.Tensor) -> torch.Tensor:
        padding = self.boundary_kernel_size // 2
        
        # 核心修复：使用 F.pad 的 'replicate' 模式手动向外扩展一圈
        # (左右上下各 pad 个像素)
        padded_mask = F.pad(mask_tokens, (padding, padding, padding, padding), mode='replicate')
        
        # 1. 膨胀 (Dilation) -> 注意这里的 padding 改成了 0，因为我们已经提前 pad 过了
        dilated = F.max_pool2d(padded_mask, kernel_size=self.boundary_kernel_size, stride=1, padding=0)
        
        # 2. 腐蚀 (Erosion) -> 同样 padding 设为 0
        # 对提前 pad 好的 mask 取负进行 max_pool，再取负回来
        eroded = -F.max_pool2d(-padded_mask, kernel_size=self.boundary_kernel_size, stride=1, padding=0)
        
        # 3. 提取边界
        boundary = (dilated - eroded).clamp(0.0, 1.0)
        
        if self.boundary_target_threshold > 0:
            boundary = (boundary > self.boundary_target_threshold).float()
            
        return boundary

    def _compute_time_weights(self, t: torch.Tensor) -> torch.Tensor:
        if self.time_weight_mode == 'high_t':
            progress = t
        elif self.time_weight_mode == 'mid_t':
            progress = 1.0 - (2.0 * t - 1.0).abs()
        else:
            progress = 1.0 - t
        weights = self.time_weight_start + progress * (self.time_weight_end - self.time_weight_start)
        return weights.clamp(min=min(self.time_weight_start, self.time_weight_end), max=max(self.time_weight_start, self.time_weight_end))

    def _compute_aux_warmup(self, global_step) -> float:
        if global_step is None or self.aux_warmup_steps <= 0:
            return 1.0
        return float(min(1.0, max(0.0, (global_step + 1) / float(self.aux_warmup_steps))))

    def forward(
        self,
        nnet,
        source_latent,
        target_latent,
        target_mask,
        autoencoder=None,
        all_config=None,
        lambda_recon: float = 1.0,
        global_step=None,
    ):
        del autoencoder, lambda_recon, all_config

        t = self._boundary_biased_sampler(target_latent)
        z0 = source_latent
        z1 = target_latent

        x_noisy = self.psi(t, x=z0, x1=z1)
        target_velocity = self.Dt_psi(t, x=z0, x1=z1)

        flow_model = self._get_flow_model(nnet)
        layer_idx = min(self.aux_layer_idx, len(flow_model.blocks) - 1)
        captured = {}

        def _capture_tokens(_, __, output):
            captured['tokens'] = output.float()

        handle = flow_model.blocks[layer_idx].register_forward_hook(_capture_tokens)
        try:
            predicted_velocity = nnet(x_noisy, t, z0, null_indicator=None)[0]
        finally:
            handle.remove()

        with self._full_precision_context(target_latent):
            predicted_velocity = torch.nan_to_num(predicted_velocity.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            target_velocity = target_velocity.float()
            loss_diff = self.mos(predicted_velocity - target_velocity)
            loss_diff = torch.nan_to_num(loss_diff, nan=1e4, posinf=1e4, neginf=1e4)

            aux_loss = torch.zeros_like(loss_diff)
            boundary_loss = torch.zeros_like(loss_diff)

            if 'tokens' in captured:
                feat_map = self._tokens_to_feature_map(captured['tokens'])
                feat_map = self.spatial_norm(feat_map)
                feat_map = self._sanitize_feature_map(feat_map)
                feat_map = self._apply_time_conditioning(feat_map, t)

                logits = self.probe_head(feat_map.float())
                logits = torch.nan_to_num(logits, nan=0.0, posinf=self.logit_clip, neginf=-self.logit_clip)
                logits = logits.clamp(-self.logit_clip, self.logit_clip)

                boundary_logits = self.boundary_head(feat_map.float())
                boundary_logits = torch.nan_to_num(boundary_logits, nan=0.0, posinf=self.logit_clip, neginf=-self.logit_clip)
                boundary_logits = boundary_logits.clamp(-self.logit_clip, self.logit_clip)

                mask_tokens = F.interpolate(target_mask.float(), size=logits.shape[-2:], mode='area')
                aux_loss = self._segmentation_loss_per_sample(logits, mask_tokens)

                boundary_target = self._mask_to_boundary_target(mask_tokens)
                boundary_loss = self._segmentation_loss_per_sample(boundary_logits, boundary_target)

            time_weights = self._compute_time_weights(t.float())
            aux_warmup = self._compute_aux_warmup(global_step)
            if self.mask_loss_weight is not None:
                # Independent-weight mode (paper Eq.: L = L_flow + lambda_mask*L_mask + lambda_bnd*L_bnd).
                # mask_loss_weight/boundary_loss_weight are the final coefficients; the shared
                # aux_loss_weight outer scale is intentionally not applied.
                weighted_aux = time_weights * (
                    self.mask_loss_weight * aux_loss +
                    self.boundary_loss_weight * boundary_loss
                )
                weighted_aux = torch.nan_to_num(weighted_aux, nan=0.0, posinf=self.aux_loss_cap, neginf=0.0)
                weighted_aux = weighted_aux.clamp(0.0, self.aux_loss_cap)
                loss = loss_diff.mean() + aux_warmup * weighted_aux.mean()
            else:
                # Legacy relative-weight mode (kept so existing configs/checkpoints behave identically).
                weighted_aux = time_weights * (aux_loss + self.boundary_loss_weight * boundary_loss)
                weighted_aux = torch.nan_to_num(weighted_aux, nan=0.0, posinf=self.aux_loss_cap, neginf=0.0)
                weighted_aux = weighted_aux.clamp(0.0, self.aux_loss_cap)
                loss = loss_diff.mean() + (self.aux_loss_weight * aux_warmup) * weighted_aux.mean()
            loss = torch.nan_to_num(loss, nan=1e4, posinf=1e4, neginf=1e4)

        loss_dict = {
            'loss_diff': loss_diff.mean().detach(),
            'loss_spatial_aux': aux_loss.mean().detach(),
            'loss_spatial_boundary': boundary_loss.mean().detach(),
            'loss_time_weight': time_weights.mean().detach(),
            'loss_aux_warmup': torch.tensor(aux_warmup, device=loss.device),
        }
        return loss, loss_dict


def build_paper_flow_matcher(config, nnet, device):
    """Build the structural-constraint flow matcher from a training config.

    Reads every hyperparameter from ``config.train`` so the two training
    scripts share one construction path.
    """
    feature_dim = nnet.flow_model.blocks[0].norm1.normalized_shape[0]
    matcher = PaperInspiredFlowMatching(
        feature_dim=feature_dim,
        sigma_noise=config.train.get('sigma_noise', 2.0),
        anchor_prob=config.train.get('anchor_prob', 0.5),
        aux_layer_idx=config.train.get('aux_layer_idx', 7),
        probe_hidden_dim=config.train.get('probe_hidden_dim', 128),
        aux_loss_weight=config.train.get('aux_loss_weight', 0.08),
        mask_loss_weight=config.train.get('mask_loss_weight', None),
        boundary_loss_weight=config.train.get('boundary_loss_weight', 0.20),
        boundary_kernel_size=config.train.get('boundary_kernel_size', 3),
        boundary_target_threshold=config.train.get('boundary_target_threshold', 0.05),
        time_weight_start=config.train.get('time_weight_start', 0.90),
        time_weight_end=config.train.get('time_weight_end', 1.25),
        time_weight_mode=config.train.get('time_weight_mode', 'low_t'),
        use_spatial_norm=config.train.get('use_spatial_norm', True),
        max_time_cond_scale=config.train.get('max_time_cond_scale', 0.05),
        max_time_cond_shift=config.train.get('max_time_cond_shift', 0.05),
        feature_clip=config.train.get('feature_clip', 6.0),
        logit_clip=config.train.get('logit_clip', 20.0),
        aux_loss_cap=config.train.get('aux_loss_cap', 4.0),
        aux_warmup_steps=config.train.get('aux_warmup_steps', 20000),
    )
    return matcher.to(device)


def load_matching_state_dict(module, state_dict):
    """Restore matcher tensors, keeping only keys whose shapes still match."""
    module_state = module.state_dict()
    filtered_state = {}
    matched = 0
    for key, value in state_dict.items():
        if key in module_state and module_state[key].shape == value.shape:
            filtered_state[key] = value
            matched += 1
    missing, unexpected = module.load_state_dict(filtered_state, strict=False)
    return matched, missing, unexpected
