import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F


def frozen_lpips_vgg() -> nn.Module:
    """LPIPS with the VGG backbone, in eval mode and without gradients.

    Under torch.distributed, rank 0 builds it first so that only one process
    downloads the backbone weights.
    """
    distributed = torch.distributed.is_initialized()
    builds_first = not distributed or torch.distributed.get_rank() == 0
    if builds_first:
        net = lpips.LPIPS(net="vgg")
    if distributed:
        torch.distributed.barrier()
    if not builds_first:
        net = lpips.LPIPS(net="vgg")
    return net.eval().requires_grad_(False)


def image_distance(fn, rendering, target, *, weighted: bool) -> torch.Tensor:
    """fn(rendering, target), without gradients when the term has no weight."""
    if weighted:
        return fn(rendering, target)
    with torch.no_grad():
        return fn(rendering, target)


class LossComputer(nn.Module):
    """Weighted sum of L2, L1 and LPIPS between rendered and target views."""

    def __init__(
        self,
        l2_loss_weight: float = 1.0,
        lpips_loss_weight: float = 0.0,
        l1_loss_weight: float = 0.0,
    ):
        super().__init__()
        self.l2_loss_weight = l2_loss_weight
        self.lpips_loss_weight = lpips_loss_weight
        self.l1_loss_weight = l1_loss_weight
        if lpips_loss_weight > 0.0:
            self.lpips_net = frozen_lpips_vgg()

    def forward(self, rendering: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Return the loss and a metrics dict.

        ``rendering`` and ``target`` hold values in [0, 1], shaped [b, v, h, w, 3].
        """
        rendering = rendering.movedim(-1, -3)
        target = target.movedim(-1, -3)
        b, v, _, h, w = rendering.shape
        rendering = rendering.reshape(b * v, 3, h, w)
        target = target.reshape(b * v, 3, h, w)

        l1 = image_distance(
            F.l1_loss, rendering, target,
            weighted=self.l1_loss_weight > 0.0,
        )
        l2 = image_distance(
            F.mse_loss, rendering, target,
            weighted=self.l2_loss_weight > 0.0,
        )
        lpips_distance = l2.new_zeros((), dtype=torch.float32)
        if self.lpips_loss_weight > 0.0:
            lpips_distance = self.lpips_net(rendering * 2.0 - 1.0, target * 2.0 - 1.0).mean()

        loss = (
            self.l2_loss_weight * l2
            + self.l1_loss_weight * l1
            + self.lpips_loss_weight * lpips_distance
        )
        with torch.no_grad():
            psnr = -10.0 * torch.log10(l2)
            values = torch.stack([loss, l1, l2, psnr, lpips_distance]).cpu().tolist()
        metrics = dict(zip(("loss", "l1_loss", "l2_loss", "psnr", "lpips_loss"), values))
        metrics["norm_lpips_loss"] = metrics["lpips_loss"] / max(metrics["l2_loss"], 1e-8)
        return loss, metrics
