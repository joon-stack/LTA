"""Native action labels: chained SO(16) rotations (LTA)."""

import torch

ACTION_LABEL_MODES = ("local_chain", "local_chain_ref12")


def reference12_parents(frames, stride_rgb):
    """Endpoint indices for the two outward stride chains rooted at RGB12."""
    if frames < 4:
        raise ValueError("RGB12 reference requires at least four endpoints")
    stride = stride_rgb // 4
    return {
        j: 3 + (1 if j > 3 else -1) * ((abs(j - 3) - 1) // stride) * stride
        for j in range(frames) if j != 3
    }


def parse_action_stride(value):
    return int(value)


def validate_action_label_mode(mode):
    if mode not in ACTION_LABEL_MODES:
        raise ValueError(f"Unknown native action label mode: {mode}")
    return mode


def validate_action_stride_rgb(stride, mode):
    validate_action_label_mode(mode)
    if (
        not isinstance(stride, int)
        or isinstance(stride, bool)
        or stride < 4
        or stride % 4
    ):
        raise ValueError("Action RGB stride must be a positive multiple of 4")
    return stride


def action_label_suffix(mode, stride=4):
    """Cache/preview version suffix; stride 4 keeps the short local-chain suffix."""
    validate_action_stride_rgb(stride, mode)
    if mode.endswith("_ref12"):
        return f"-{mode.replace('_', '-')}-s{stride}-v1"
    return "-local-chain-v1" if stride == 4 else f"-local-chain-s{stride}-v1"


def action_shape(mode):
    validate_action_label_mode(mode)
    return (4, 16, 16)


@torch.no_grad()
def encode_endpoint_actions(
    geometry, endpoints, *, mode, batch_size=20, action_stride_rgb=4
):
    """Encode RGB [B,F,H,W,3] as SO labels.

    geometry(view, reference) maps the view into the reference. Local edges
    therefore compose on the right: G_0,t = G_0,anchor @ G_anchor,t.
    Endpoints stay four RGB frames apart; anchors are action_stride_rgb apart.
    Each endpoint uses the preceding anchor (strictly earlier, even at anchors).
    """
    validate_action_stride_rgb(action_stride_rgb, mode)
    if endpoints.ndim != 5 or endpoints.shape[-1] != 3 or endpoints.shape[1] < 1:
        raise ValueError("Expected at least one ordered RGB endpoint [B,F,H,W,3]")
    if batch_size < 1:
        raise ValueError("Action encoding batch size must be positive")
    if mode.endswith("_ref12"):
        batch, frames, height, width, channels = endpoints.shape
        parents = reference12_parents(frames, action_stride_rgb)
        order = sorted(parents, key=lambda j: abs(j - 3))
        shape = action_shape(mode)
        edges = {}
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            views = endpoints[:, indices].reshape(-1, 1, height, width, channels)
            references = endpoints[:, [parents[j] for j in indices]].reshape(-1, height, width, channels)
            encoded = geometry(views, references)
            if encoded.shape != (batch * len(indices), 1, *shape):
                raise ValueError("Unexpected RGB12 edge action shape")
            edges.update(zip(indices, encoded.reshape(batch, len(indices), *shape).float().unbind(1)))
        # geometry returns attention injection R=G.T. Backward edges are encoded
        # from actual reversed image pairs, never inferred by negation/inversion.
        with torch.autocast(endpoints.device.type, enabled=False):
            root = torch.eye(16, device=endpoints.device).expand(batch, 4, 16, 16)
            actions = {3: root}
            for j in order:
                parent = actions[parents[j]]
                actions[j] = parent @ edges[j]
            return torch.stack([actions[j] for j in range(frames)], dim=1)
    batch, frames, height, width, channels = endpoints.shape
    stride_latents = action_stride_rgb // 4
    anchors = [((j - 1) // stride_latents) * stride_latents for j in range(1, frames)]
    edges = []
    for start in range(1, frames, batch_size):
        stop = min(start + batch_size, frames)
        views = endpoints[:, start:stop].reshape(-1, 1, height, width, channels)
        references = endpoints[:, anchors[start - 1 : stop - 1]].reshape(
            -1, height, width, channels
        )
        edges.append(
            geometry(views, references).reshape(batch, stop - start, 4, 16, 16).float()
        )
    # Do not average matrices, reverse multiplication order, or feed the raw
    # local edges as independent absolute frame labels to attention.
    with torch.autocast(endpoints.device.type, enabled=False):
        root = torch.eye(16, device=endpoints.device).expand(batch, 4, 16, 16)
        actions = [root]
        if edges:
            for anchor, edge in zip(anchors, torch.cat(edges, dim=1).unbind(dim=1)):
                actions.append(actions[anchor] @ edge.float())
        return torch.stack(actions, dim=1)
