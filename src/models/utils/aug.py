"""
Color jitter + Gaussian blur augmentation.

Shape-generic primitives: seeds [*S], x [*S, H, W, 3].
Sampling policy is handled by the caller.
"""

import torch
import torch.nn.functional as F



# ── RGB ↔ HSV (batched, channel-last) ───────────────────────────────

def _rgb_to_hsv(img: torch.Tensor) -> torch.Tensor:
    """[..., 3] RGB in [0,1] → [..., 3] HSV  (H ∈ [0,1])."""
    r, g, b = img.unbind(-1)
    maxc, argmax = img.max(-1)
    minc, _ = img.min(-1)
    diff = maxc - minc

    s = torch.where(maxc > 1e-8, diff / maxc, torch.zeros_like(maxc))

    h = torch.zeros_like(maxc)
    mask = diff > 1e-7
    mr = (argmax == 0) & mask
    mg = (argmax == 1) & mask
    mb = (argmax == 2) & mask
    # Boolean gathers/scatters require GPU-to-CPU size synchronization. Dense
    # selection keeps the same branch arithmetic without dynamic-size tensors.
    safe_diff = torch.where(mask, diff, torch.ones_like(diff))
    h = torch.where(mr, ((g - b) / safe_diff) % 6.0, h)
    h = torch.where(mg, (b - r) / safe_diff + 2.0, h)
    h = torch.where(mb, (r - g) / safe_diff + 4.0, h)
    h = (h / 6.0) % 1.0

    return torch.stack([h, s, maxc], -1)


def _hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    """[..., 3] HSV → [..., 3] RGB in [0,1]."""
    h, s, v = hsv.unbind(-1)
    i = (h * 6.0).long() % 6
    f = (h * 6.0).frac()
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    c = [i == k for k in range(6)]
    r = torch.where(c[0], v, torch.where(c[1], q, torch.where(
        c[2], p, torch.where(c[3], p, torch.where(c[4], t, v)))))
    g = torch.where(c[0], t, torch.where(c[1], v, torch.where(
        c[2], v, torch.where(c[3], q, torch.where(c[4], p, p)))))
    b = torch.where(c[0], p, torch.where(c[1], p, torch.where(
        c[2], t, torch.where(c[3], v, torch.where(c[4], v, q)))))
    return torch.stack([r, g, b], -1)


# ── Batched colour primitives ([N, H, W, 3] in [0,1]) ──────────────

def _apply_brightness(img, delta):
    return torch.clamp(img + delta[:, None, None, None], 0, 1)

def _apply_contrast(img, factor):
    mean = img.mean(dim=(1, 2), keepdim=True)
    return torch.clamp(mean + (img - mean) * factor[:, None, None, None], 0, 1)

def _apply_saturation(img, factor):
    w = img.new_tensor([0.2989, 0.5870, 0.1140])
    gray = (img * w).sum(-1, keepdim=True)
    return torch.clamp(gray + (img - gray) * factor[:, None, None, None], 0, 1)

def _apply_hue(img, delta):
    hsv = _rgb_to_hsv(img)
    h = (hsv[..., 0] + delta[:, None, None]) % 1.0
    return torch.clamp(_hsv_to_rgb(torch.stack([h, hsv[..., 1], hsv[..., 2]], -1)), 0, 1)

_OPS = [_apply_brightness, _apply_contrast, _apply_saturation, _apply_hue]


# ── Color jitter ─────────────────────────────────────────────────────

def color_jitter(
    seeds: torch.LongTensor,            # [*S]
    x: torch.Tensor,                    # [*S, H, W, 3]  in [-1, 1]
    p_apply: float = 0.8,
    d_bright: float = 0.2,
    d_cont: float = 0.2,
    d_sat: float = 0.2,
    d_hue: float = 0.05,
) -> torch.Tensor:
    S = seeds.shape
    H, W, C = x.shape[-3:]
    N = seeds.numel()
    device, dtype = x.device, x.dtype

    flat_seeds = seeds.detach().reshape(-1).cpu()
    do_apply = torch.zeros(N, dtype=torch.bool)
    perms    = torch.zeros(N, 4, dtype=torch.long)
    p_b      = torch.zeros(N, dtype=dtype)
    p_c      = torch.zeros(N, dtype=dtype)
    p_s      = torch.zeros(N, dtype=dtype)
    p_h      = torch.zeros(N, dtype=dtype)

    for i in range(N):
        g = torch.Generator()
        g.manual_seed(int(flat_seeds[i].item()))
        do_apply[i] = torch.rand(1, generator=g).item() <= p_apply
        perms[i]    = torch.randperm(4, generator=g)
        p_b[i] = (2.0 * torch.rand(1, generator=g).item() - 1.0) * d_bright
        p_c[i] = 1.0 + (2.0 * torch.rand(1, generator=g).item() - 1.0) * d_cont
        p_s[i] = 1.0 + (2.0 * torch.rand(1, generator=g).item() - 1.0) * d_sat
        p_h[i] = (2.0 * torch.rand(1, generator=g).item() - 1.0) * d_hue

    do_apply = do_apply.to(device, non_blocking=True)
    params = torch.stack((p_b, p_c, p_s, p_h)).to(device, non_blocking=True).unbind(0)
    # Prepare all sixteen groups on CPU, then upload their indices together.
    # This avoids a blocking host transfer between each pair of GPU operations.
    groups_cpu = [
        torch.where(perms[:, step] == op_id)[0]
        for step in range(4) for op_id in range(4)
    ]
    group_sizes = [indices.numel() for indices in groups_cpu]
    groups = torch.cat(groups_cpu).to(device, non_blocking=True).split(group_sizes)

    img = (x.reshape(N, H, W, C) + 1.0) / 2.0
    original = img.clone()

    for step in range(4):
        # Permutations are already sampled on CPU. Group there and process only
        # the selected operation for each image, preserving its operation order.
        result = torch.empty_like(img)
        # The contrast mean is taken over the whole batch, so its reduction does
        # not depend on which images draw the contrast operation.
        contrast_mean = img.mean(dim=(1, 2), keepdim=True)
        for op_id, (op, parameter) in enumerate(zip(_OPS, params)):
            group_id = step * 4 + op_id
            if group_sizes[group_id]:
                indices = groups[group_id]
                selected = img[indices]
                if op_id == 1:
                    mean = contrast_mean[indices]
                    result[indices] = torch.clamp(
                        mean + (selected - mean) * parameter[indices, None, None, None], 0, 1
                    )
                else:
                    result[indices] = op(selected, parameter[indices])
        img = result

    img = torch.where(do_apply[:, None, None, None], img, original)
    return torch.clamp(2.0 * img - 1.0, -1.0, 1.0).reshape(*S, H, W, C)


# ── Gaussian blur ────────────────────────────────────────────────────

def _gaussian_blur_separable(img, sigmas, kernel_size, flags):
    """Fully-vectorised separable blur with per-sample sigma."""
    N, H, W, C = img.shape
    device, dtype = img.device, img.dtype
    K = kernel_size

    r = torch.arange(K, device=device, dtype=dtype) - K // 2
    kernels = torch.exp(-r[None, :] ** 2 / (2.0 * sigmas[:, None] ** 2 + 1e-8))
    kernels = kernels / kernels.sum(1, keepdim=True)

    kv = kernels[:, None, :].expand(N, C, K).reshape(N * C, 1, K, 1)
    kh = kernels[:, None, :].expand(N, C, K).reshape(N * C, 1, 1, K)

    x = img.permute(0, 3, 1, 2).reshape(1, N * C, H, W)
    pad = K // 2
    x = F.conv2d(x, kv, padding=(pad, 0), groups=N * C)
    x = F.conv2d(x, kh, padding=(0, pad), groups=N * C)
    blurred = x.reshape(N, C, H, W).permute(0, 2, 3, 1)

    return torch.where(flags[:, None, None, None], blurred, img)


def random_gaussian_blur(
    seeds: torch.LongTensor,            # [*S]
    x: torch.Tensor,                    # [*S, H, W, 3]  in [-1, 1]
    p: float = 0.25,
    min_sigma: float = 0.1,
    max_sigma: float = 1.0,
    kernel_size: int = 5,
) -> torch.Tensor:
    S = seeds.shape
    H, W, C = x.shape[-3:]
    N = seeds.numel()
    device, dtype = x.device, x.dtype

    flat_seeds = seeds.detach().reshape(-1).cpu()
    flags  = torch.zeros(N, dtype=torch.bool)
    sigmas = torch.zeros(N, dtype=dtype)

    for i in range(N):
        g = torch.Generator()
        g.manual_seed(int(flat_seeds[i].item()))
        flags[i]  = torch.rand(1, generator=g).item() < p
        sigmas[i] = min_sigma + torch.rand(1, generator=g).item() * (max_sigma - min_sigma)

    flags  = flags.to(device, non_blocking=True)
    sigmas = sigmas.to(device, non_blocking=True)

    out = _gaussian_blur_separable(x.reshape(N, H, W, C), sigmas, kernel_size, flags)
    return torch.clamp(out, -1.0, 1.0).reshape(*S, H, W, C)
