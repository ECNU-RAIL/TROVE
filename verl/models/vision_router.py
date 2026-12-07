"""
Question-image conditioned relational Router for TROVE.

Computes B×C sigmoid weight matrix from pre-merge visual tokens U, question representation,
and spatial layout metadata. Uses multiplicative dynamic query and relational 2-D offsets.
"""

import math
from contextlib import nullcontext

import torch
import torch.nn as nn


def _autocast_disabled(device: torch.device):
    """Disable ambient autocast on backends that expose torch.autocast."""
    if device.type in ("cuda", "cpu", "xpu", "mps"):
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


class QuestionImageRelationalRouter(nn.Module):
    """
    Trainable Router that computes token-level importance weights M ∈ [B,C] for pre-merge
    visual tokens U ∈ [B,C,d_u], conditioned on question representation h_q ∈ [B,d_q]
    and spatial image layout.

    Architecture:
    1. Project U and h_q to common dimension d_h; RMS-normalize visual keys
    2. Compute global mean representation from the normalized visual keys
    3. Form dynamic query: q_dyn = P_q(h_q) ⊙ P_g(g)  (multiplicative interaction)
    4. RMS-normalize the dynamic query, scale the dot product by sqrt(d_h),
       then add 2-D relative offsets
    5. Apply sigmoid: M = sigmoid(scores / temperature)

    No MLP scoring head, no token reduction, no spatial block aggregation, no K-means.
    All C tokens are preserved in output weights.
    """

    def __init__(
        self,
        u_dim: int,
        q_dim: int,
        hidden_dim: int = 512,
        temperature: float = 1.0,
        relational_lambda: float = 0.5,
        max_relative_distance: int = 32,
    ):
        """
        Args:
            u_dim: Dimension of pre-merge visual tokens U
            q_dim: Dimension of question representation h_q
            hidden_dim: Common projection dimension
            temperature: Temperature for sigmoid normalization
            relational_lambda: Weight for relational 2-D offset bias
            max_relative_distance: Maximum relative distance to encode
        """
        super().__init__()

        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if relational_lambda < 0:
            raise ValueError(f"relational_lambda must be non-negative, got {relational_lambda}")
        if max_relative_distance <= 0:
            raise ValueError(f"max_relative_distance must be positive, got {max_relative_distance}")

        self.u_dim = u_dim
        self.q_dim = q_dim
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.relational_lambda = relational_lambda
        self.max_relative_distance = max_relative_distance

        # Projections to common dimension
        self.proj_u = nn.Linear(u_dim, hidden_dim, bias=False)
        self.proj_q = nn.Linear(q_dim, hidden_dim, bias=False)
        self.proj_g = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Bilinear scoring: q^T W u (no MLP head)
        self.score_weight = nn.Parameter(torch.randn(hidden_dim, hidden_dim) / math.sqrt(hidden_dim))

        # 2-D relative position embeddings for row and column offsets
        num_buckets = 2 * max_relative_distance + 1
        self.rel_row_embed = nn.Embedding(num_buckets, 1)
        self.rel_col_embed = nn.Embedding(num_buckets, 1)

        self._init_weights()
        # Detached scalars only: never retain a Teacher/meta graph between calls.
        self.last_diagnostics: dict[str, float] = {}

    @staticmethod
    def _normalize_score_vector(value: torch.Tensor) -> torch.Tensor:
        # Normalize EACH feature vector, not weights across visual positions.
        # This preserves the Router's ability to raise/lower all evidence gates.
        # No affine gain or new trainable parameters; epsilon is numerical only.
        return value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)

    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        nn.init.xavier_uniform_(self.proj_u.weight)
        nn.init.xavier_uniform_(self.proj_q.weight)
        nn.init.xavier_uniform_(self.proj_g.weight)
        nn.init.normal_(self.rel_row_embed.weight, std=0.02)
        nn.init.normal_(self.rel_col_embed.weight, std=0.02)

    def _relation_summary_from_counts(
        self,
        coordinate_counts: torch.Tensor,
        target_coordinates: torch.Tensor,
        embedding: nn.Embedding,
    ) -> torch.Tensor:
        """Average a clipped 1-D relative embedding without forming pairwise offsets.

        For target coordinate ``x`` this computes exactly
        ``sum_y count[y] * embedding[clip(y - x)] / sum(count)``.  The two
        clipped edge buckets are obtained from a prefix sum and the interior
        buckets are shifted one at a time.  Every intermediate tensor is
        one-dimensional, so this is O(C) memory instead of the old O(C²)
        relation matrix.  A loop over the (at most ``2 * max_relative_distance``)
        relevant offsets keeps the implementation linear in the number of
        coordinates when the distance cap is larger than the grid.
        """
        num_coordinates = coordinate_counts.numel()
        distance = self.max_relative_distance
        counts = coordinate_counts.to(dtype=embedding.weight.dtype)
        prefix = torch.cat((counts.new_zeros(1), counts.cumsum(dim=0)))
        total = prefix[-1]

        # y - x <= -distance and y - x >= distance, respectively.
        lower = prefix[(target_coordinates - distance + 1).clamp(min=0, max=num_coordinates)]
        upper = total - prefix[(target_coordinates + distance).clamp(min=0, max=num_coordinates)]
        embedding_values = embedding.weight[:, 0]
        summary = lower * embedding_values[0] + upper * embedding_values[-1]

        # The remaining buckets correspond to one shifted source coordinate.
        first_offset = max(-distance + 1, -(num_coordinates - 1))
        last_offset = min(distance - 1, num_coordinates - 1)
        for offset in range(first_offset, last_offset + 1):
            source_coordinates = target_coordinates + offset
            valid = (source_coordinates >= 0) & (source_coordinates < num_coordinates)
            safe_source_coordinates = source_coordinates.clamp(0, num_coordinates - 1)
            summary = summary + (
                valid.to(dtype=summary.dtype)
                * counts[safe_source_coordinates]
                * embedding_values[offset + distance]
            )

        return summary / total

    def _compute_2d_relative_bias_summary(
        self,
        num_tokens: int,
        num_frames: int,
        grid_h: int,
        grid_w: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return the per-token mean 2-D relation in O(C) memory.

        This is the algebraic equivalent of ``relative_bias.mean(dim=0)`` for
        the former dense pairwise matrix: for each target token it averages
        the learned row and column relation over all source tokens.  Video
        frames use the same 2-D coordinates, repeated frame by frame, rather
        than continuing the row numbering across frames.  Only coordinate
        histograms, prefix sums, and the final ``[C]`` summary are materialized.
        """
        if num_tokens != num_frames * grid_h * grid_w:
            raise ValueError(
                f"Layout implies {num_frames * grid_h * grid_w} tokens, but got {num_tokens}"
            )

        frame_positions = torch.arange(grid_h * grid_w, device=device)
        row_indices = (frame_positions // grid_w).repeat(num_frames)
        col_indices = (frame_positions % grid_w).repeat(num_frames)
        row_counts = torch.bincount(row_indices, minlength=grid_h)
        col_counts = torch.bincount(col_indices, minlength=grid_w)
        row_targets = torch.arange(grid_h, device=device)
        col_targets = torch.arange(grid_w, device=device)

        row_summary = self._relation_summary_from_counts(row_counts, row_targets, self.rel_row_embed)
        col_summary = self._relation_summary_from_counts(col_counts, col_targets, self.rel_col_embed)
        return row_summary[row_indices] + col_summary[col_indices]

    def forward(
        self,
        U: torch.Tensor,
        h_q: torch.Tensor,
        image_grid_thw: torch.Tensor | None = None,
        spatial_merge_size: int = 1,
    ) -> torch.Tensor:
        """
        Compute Router weights M ∈ [B,C] from pre-merge tokens.

        Args:
            U: Pre-merge visual tokens [B, C, d_u]
            h_q: Question representation [B, d_q]
            image_grid_thw: Image grid metadata [B, 3] with (num_frames, height, width).
                For batched single images, each row describes the corresponding U item.
                With a flattened multi-image batch, rows describe the images when C is equal
                across images.
            spatial_merge_size: Side of a Qwen patch block in the pre-merge token sequence.

        Returns:
            M: Router weights [B, C] in range [0, 1]
        """
        if U.dim() != 3:
            raise ValueError(f"U must have shape [B,C,d_u], got {tuple(U.shape)}")
        if h_q.dim() != 2:
            raise ValueError(f"h_q must have shape [B,d_q], got {tuple(h_q.shape)}")
        B, C, d_u = U.shape
        device = U.device

        # Validate inputs
        if d_u != self.u_dim:
            raise ValueError(f"Expected U dimension {self.u_dim}, got {d_u}")
        if h_q.shape != (B, self.q_dim):
            raise ValueError(f"Expected h_q shape [{B}, {self.q_dim}], got {tuple(h_q.shape)}")
        if not torch.isfinite(U).all():
            raise ValueError("U contains non-finite values")
        if not torch.isfinite(h_q).all():
            raise ValueError("h_q contains non-finite values")

        # The visual tower runs under FSDP mixed precision, while the standalone
        # Router is intentionally kept in its configured parameter dtype (normally
        # float32). Cast inputs to the Router device/dtype and disable any outer
        # autocast scope so the standalone module's dtype policy is authoritative.
        router_parameter = self.proj_u.weight
        router_device = router_parameter.device
        U_router = U.to(device=router_device, dtype=router_parameter.dtype)
        h_q_router = h_q.to(device=self.proj_q.weight.device, dtype=self.proj_q.weight.dtype)
        device = router_device

        with _autocast_disabled(device):
            # Project to common dimension
            U_proj = self._normalize_score_vector(self.proj_u(U_router))

            # Global mean representation
            g = U_proj.mean(dim=1)  # [B, hidden_dim]

            # Multiplicative dynamic query
            q_base = self.proj_q(h_q_router)  # [B, hidden_dim]
            g_gated = self.proj_g(g)  # [B, hidden_dim]
            q_dyn = q_base * g_gated  # [B, hidden_dim] element-wise product

            # Bilinear scoring: q^T W U for each token
            q_transformed = self._normalize_score_vector(torch.matmul(q_dyn, self.score_weight))
            scores = torch.bmm(q_transformed.unsqueeze(1), U_proj.transpose(1, 2)).squeeze(1)
            scores = scores / math.sqrt(self.hidden_dim)

        # Add a per-token 2-D relational summary.  It is the exact mean of the
        # learned pairwise relation for each token, but is computed from 1-D
        # coordinate histograms instead of materializing a C×C matrix.
        if image_grid_thw is not None and self.relational_lambda > 0:
            grid = torch.as_tensor(image_grid_thw, device=device)
            if grid.dim() != 2 or grid.shape[-1] != 3:
                raise ValueError(f"image_grid_thw must have shape [B,3] or [num_images,3], got {tuple(grid.shape)}")
            if not torch.isfinite(grid).all() or not torch.equal(grid, grid.round()):
                raise ValueError("image_grid_thw must contain finite integer values")
            if (grid <= 0).any():
                raise ValueError("image_grid_thw values (num_frames, height, width) must be positive")
            grid = grid.to(dtype=torch.long)

            def relation_summary(image_grid: torch.Tensor) -> torch.Tensor:
                num_frames, grid_h, grid_w = [int(value) for value in image_grid.tolist()]
                count = num_frames * grid_h * grid_w
                bias = self._compute_2d_relative_bias_summary(
                    count, num_frames, grid_h, grid_w, device
                )
                block = spatial_merge_size
                if block <= 0 or grid_h % block or grid_w % block:
                    raise ValueError("The spatial merge size must divide both crop grid dimensions")
                # Qwen serializes each block before moving on to the next block.
                return (bias.reshape(num_frames, grid_h // block, block, grid_w // block, block)
                        .permute(0, 1, 3, 2, 4).reshape(-1))

            if grid.shape[0] == B:
                rel_bias = torch.stack([relation_summary(grid[i]) for i in range(B)], dim=0)
                if rel_bias.shape[1] != C:
                    expected = [int(row[0] * row[1] * row[2]) for row in grid.tolist()]
                    raise ValueError(
                        f"image_grid_thw token counts {expected} do not match U token count {C}"
                    )
            else:
                # Rows can describe multiple images in one flattened sample.  For
                # B > 1, consume rows in order into consecutive samples whenever
                # each sample's image counts add up to C; this also supports a
                # different number of images per sample without padding/aggregation.
                rel_bias_rows = []
                layout_index = 0
                for batch_idx in range(B):
                    remaining = C
                    pieces = []
                    while remaining > 0 and layout_index < grid.shape[0]:
                        image_grid = grid[layout_index]
                        count = int(torch.prod(image_grid).item())
                        if count > remaining:
                            break
                        pieces.append(relation_summary(image_grid))
                        remaining -= count
                        layout_index += 1
                    if remaining != 0:
                        raise ValueError(
                            f"Cannot map image_grid_thw rows to sample {batch_idx}: "
                            f"expected {C} tokens, {C - remaining} mapped"
                        )
                    rel_bias_rows.append(torch.cat(pieces, dim=0))
                if layout_index != grid.shape[0]:
                    raise ValueError(
                        f"image_grid_thw describes extra image tokens after mapping {B} samples"
                    )
                rel_bias = torch.stack(rel_bias_rows, dim=0)

            scores = scores + self.relational_lambda * rel_bias.to(dtype=scores.dtype)

        # Eq. (15) uses the combined score directly; feature RMS is applied upstream.

        # Apply temperature and sigmoid. Monitoring must not create a second
        # gradient path or retain a full activation tensor on the module.
        logits = scores / self.temperature
        weights = torch.sigmoid(logits)
        with torch.no_grad():
            values = torch.stack((
                logits.min(), logits.max(), logits.mean(),
                (weights == 0).to(weights.dtype).mean(),
                (weights == 1).to(weights.dtype).mean(),
                (weights * (1 - weights)).mean(),
            )).detach().cpu().tolist()
        self.last_diagnostics = dict(zip((
            "router_score_min", "router_score_max", "router_score_mean",
            "router_zero_fraction", "router_one_fraction", "router_sigmoid_derivative_mean",
        ), values))
        return weights


@torch.no_grad()
def evidence_strength_metrics(
    evidence: torch.Tensor, visual_rms: torch.Tensor, merge_area: int,
) -> dict[str, float]:
    """Measure the residual actually added to merged image tokens, without scaling it.

    visual_rms contains one RMS per original post-merge image representation.
    Pooling matches qwen3_5._get_input_embeds; pre-merge magnitude alone can
    overestimate the residual after neighbouring evidence tokens cancel out.
    """
    if evidence.ndim != 3 or merge_area <= 0 or evidence.shape[1] % merge_area:
        raise ValueError("Evidence monitoring requires [B,C,D] with a valid spatial merge area")
    if visual_rms.shape != evidence.shape[:1]:
        raise ValueError("Visual RMS must contain one reference value per evidence sample")
    value = evidence.detach().float()
    merged = value.reshape(value.shape[0], value.shape[1] // merge_area, merge_area, value.shape[-1]).mean(2)
    # Norm reductions avoid allocating another [B,C,D] squared tensor just
    # for logging on a training run already close to its GPU memory limit.
    pre_rms = torch.linalg.vector_norm(value, dim=(1, 2)) / math.sqrt(value.shape[1] * value.shape[2])
    merged_rms = torch.linalg.vector_norm(merged, dim=(1, 2)) / math.sqrt(merged.shape[1] * merged.shape[2])
    reference = visual_rms.detach().to(device=value.device, dtype=value.dtype)
    ratio = merged_rms / reference.clamp_min(1e-12)
    values = torch.stack((pre_rms.mean(), merged_rms.mean(), reference.mean(), ratio.mean(), ratio.max())).cpu().tolist()
    return dict(zip(("evidence_premerge_rms", "evidence_merged_rms", "visual_token_rms",
                     "evidence_to_visual_rms", "evidence_to_visual_rms_max"), values))


def build_router_evidence(
    M: torch.Tensor,
    U: torch.Tensor,
    evidence_proj: nn.Module,
    evidence_scale: float = 1.0,
    *,
    visual_rms: torch.Tensor,
) -> torch.Tensor:
    """
    Align per-image projected RMS to the original visual RMS, THEN apply M.

    P = P_e(U); a = stopgrad(visual_rms) / sqrt(mean(P**2) + 1e-6)
    E = evidence_scale * M * a * P

    The denominator uses ALL pre-merge projected tokens of each image, never
    a batch average or gated/merged evidence. It remains differentiable through
    the projection, including double backward. a is independent of M: scaling
    all gates by k still scales E by k. Mean-pooling cannot increase global RMS,
    so for 0 <= M <= 1 and evidence_scale=1 the merged RMS is <= visual_rms.

    Args:
        M: Router weights [B, C]
        U: Pre-merge visual tokens [B, C, d_u]
        evidence_proj: Projection layer P_e: d_u -> d_v
        evidence_scale: Scaling factor for evidence magnitude
        visual_rms: Detached per-image original post-merge RMS, shape [B]. Required
            so an old actor caller cannot silently bypass amplitude alignment.

    Returns:
        E: Weighted evidence [B, C, d_v], pooled and added to existing image tokens
    """
    if M.shape != (U.shape[0], U.shape[1]):
        raise ValueError(f"M shape {M.shape} incompatible with U shape {U.shape}")
    if visual_rms.shape != U.shape[:1]:
        raise ValueError("Evidence alignment requires one visual RMS per image")

    # Keep the evidence projection's parameter dtype authoritative, just as in
    # the Router forward path.  Visual features are BF16 under FSDP mixed
    # precision, whereas the standalone Router modules default to FP32.
    projection_parameter = next(evidence_proj.parameters(), None)
    if projection_parameter is None:
        U_projected = U
    else:
        U_projected = U.to(device=projection_parameter.device, dtype=projection_parameter.dtype)

    if projection_parameter is None:
        with _autocast_disabled(U_projected.device):
            U_proj = evidence_proj(U_projected)  # [B, C, d_v]
    else:
        with _autocast_disabled(projection_parameter.device):
            U_proj = evidence_proj(U_projected)  # [B, C, d_v]

    with _autocast_disabled(U_proj.device):
        # BF16 projection is supported, but normalization/gating must not lose
        # small differences. Preserve FP64 for finite-difference checks.
        projected = U_proj if U_proj.dtype == torch.float64 else U_proj.float()
        reference = visual_rms.detach().to(device=projected.device, dtype=projected.dtype)
        if not torch.isfinite(reference).all() or (reference < 0).any():
            raise ValueError("Visual RMS must be finite and nonnegative")
        # A dot-product reduction avoids a full [B,C,D] squared allocation.
        # Unlike norm(...).square(), it also has finite second derivatives at P=0.
        mean_square = torch.einsum("bcd,bcd->b", projected, projected) / (projected.shape[1] * projected.shape[2])
        if not torch.isfinite(mean_square).all():
            raise FloatingPointError("Non-finite projected evidence magnitude")
        alignment = reference * torch.rsqrt(mean_square + 1e-6)
        # Combine the small [B,C] factors to avoid allocating a second full
        # normalized evidence tensor. This is algebraically alignment-before-M.
        gates = M.to(device=projected.device, dtype=projected.dtype) * alignment[:, None] * evidence_scale
        E = projected * gates.unsqueeze(-1)

    return E
