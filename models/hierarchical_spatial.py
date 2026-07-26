"""Temporal-conditioned multi-hypothesis localization for RCL-STPP.

This version upgrades the original hard region-plus-offset idea into a
Temporal-Conditioned Multi-Hypothesis (TCMH) spatial head:
1. predict a region distribution,
2. keep the top-K candidate regions,
3. decode one fine-grained hypothesis per candidate,
4. fuse them softly into the final location.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RegionClassificationHead(nn.Module):
    """Predict a coarse spatial region from context and optional time cues."""

    def __init__(
        self,
        context_dim: int = 256,
        hidden_dim: int = 256,
        grid_size: int = 16,
        dropout: float = 0.1,
        temporal_dim: int = 0,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_regions = grid_size * grid_size
        input_dim = context_dim + temporal_dim

        self.region_classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, self.num_regions),
        )
        self.region_embedding = nn.Embedding(self.num_regions, hidden_dim // 4)

    def forward(
        self,
        context_embedding: torch.Tensor,
        temporal_embedding: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if temporal_embedding is not None:
            classifier_input = torch.cat([context_embedding, temporal_embedding], dim=-1)
        else:
            classifier_input = context_embedding

        region_logits = self.region_classifier(classifier_input)
        region_probs = F.softmax(region_logits, dim=-1)
        return region_logits, region_probs

    @staticmethod
    def compute_loss(region_logits: torch.Tensor, target_region: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(region_logits, target_region)


class OffsetRegressionHead(nn.Module):
    """Decode a fine-grained offset inside each candidate region."""

    def __init__(
        self,
        context_dim: int = 256,
        region_emb_dim: int = 64,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        temporal_dim: int = 0,
    ):
        super().__init__()
        input_dim = context_dim + region_emb_dim + temporal_dim
        self.offset_regressor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )
        self.beta = 0.1

    def forward(
        self,
        context_embedding: torch.Tensor,
        region_emb: torch.Tensor,
        temporal_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pieces = [context_embedding, region_emb]
        if temporal_embedding is not None:
            pieces.append(temporal_embedding)
        x = torch.cat(pieces, dim=-1)
        offset = self.offset_regressor(x)
        return torch.tanh(offset) * 0.5

    def compute_loss(self, pred_offset: torch.Tensor, target_offset: torch.Tensor) -> torch.Tensor:
        return F.smooth_l1_loss(pred_offset, target_offset, beta=self.beta)


class HierarchicalSpatialPredictor(nn.Module):
    """Temporal-conditioned multi-hypothesis spatial predictor."""

    def __init__(
        self,
        context_dim: int = 256,
        hidden_dim: int = 256,
        grid_size: int = 16,
        dropout: float = 0.1,
        lambda_region: float = 1.0,
        lambda_offset: float = 2.0,
        temporal_feature_dim: int = 0,
        num_hypotheses: int = 4,
        lambda_hypothesis: float = 1.0,
        lambda_best: float = 0.5,
        hypothesis_temperature: float = 0.7,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.lambda_region = lambda_region
        self.lambda_offset = lambda_offset
        self.lambda_hypothesis = lambda_hypothesis
        self.lambda_best = lambda_best
        self.temporal_feature_dim = temporal_feature_dim
        self.temporal_embedding_dim = hidden_dim // 2 if temporal_feature_dim > 0 else 0
        self.num_hypotheses = max(1, int(num_hypotheses))
        self.hypothesis_temperature = max(float(hypothesis_temperature), 1e-4)
        self.region_emb_dim = hidden_dim // 4
        self.soft_region_tau = 0.75 / max(float(grid_size), 1.0)
        self.soft_region_weight = 0.7
        self.hard_region_weight = 0.3
        self.euclidean_loss_weight = 0.6

        if temporal_feature_dim > 0:
            self.temporal_encoder = nn.Sequential(
                nn.Linear(temporal_feature_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, self.temporal_embedding_dim),
                nn.GELU(),
            )
        else:
            self.temporal_encoder = None

        self.region_head = RegionClassificationHead(
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            grid_size=grid_size,
            dropout=dropout,
            temporal_dim=self.temporal_embedding_dim,
        )
        self.offset_head = OffsetRegressionHead(
            context_dim=context_dim,
            region_emb_dim=self.region_emb_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            temporal_dim=self.temporal_embedding_dim,
        )
        hypothesis_score_input_dim = context_dim + self.region_emb_dim + self.temporal_embedding_dim + 3
        self.hypothesis_score_head = nn.Sequential(
            nn.Linear(hypothesis_score_input_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.hypothesis_refine_head = nn.Sequential(
            nn.Linear(hypothesis_score_input_dim - 1, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )
        fusion_refine_input_dim = context_dim + self.temporal_embedding_dim + 4
        self.fusion_refine_head = nn.Sequential(
            nn.Linear(fusion_refine_input_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )
        self.register_buffer('region_centers', self._create_region_centers(grid_size))

    def _create_region_centers(self, grid_size: int) -> torch.Tensor:
        cell_size = 1.0 / grid_size
        centers = []
        for row in range(grid_size):
            for col in range(grid_size):
                centers.append([(col + 0.5) * cell_size, (row + 0.5) * cell_size])
        return torch.tensor(centers, dtype=torch.float32)

    def _encode_temporal(self, temporal_features: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if self.temporal_encoder is None or temporal_features is None:
            return None
        return self.temporal_encoder(temporal_features)

    def _location_to_region(self, location: torch.Tensor) -> torch.Tensor:
        location = torch.clamp(location, 0.0, 1.0)
        grid_x = (location[:, 0] * self.grid_size).long().clamp(0, self.grid_size - 1)
        grid_y = (location[:, 1] * self.grid_size).long().clamp(0, self.grid_size - 1)
        return grid_y * self.grid_size + grid_x

    def _build_soft_region_targets(self, target_location: torch.Tensor) -> torch.Tensor:
        diff = target_location.unsqueeze(1) - self.region_centers.unsqueeze(0)
        dist_sq = diff.pow(2).sum(dim=-1)
        tau_sq = max(self.soft_region_tau ** 2, 1e-6)
        return F.softmax(-dist_sq / tau_sq, dim=-1)

    def _decode_hypotheses(
        self,
        context_embedding: torch.Tensor,
        region_probs: torch.Tensor,
        temporal_embedding: Optional[torch.Tensor],
    ):
        batch_size, num_regions = region_probs.shape
        top_k = min(self.num_hypotheses, num_regions)
        topk_probs, topk_indices = torch.topk(region_probs, k=top_k, dim=-1)
        base_logits = torch.log(topk_probs.clamp(min=1e-8)) / self.hypothesis_temperature

        region_centers = self.region_centers[topk_indices]
        region_emb = self.region_head.region_embedding(topk_indices)

        flat_context = context_embedding.unsqueeze(1).expand(-1, top_k, -1).reshape(batch_size * top_k, -1)
        flat_region_emb = region_emb.reshape(batch_size * top_k, -1)
        flat_temporal = None
        if temporal_embedding is not None:
            flat_temporal = temporal_embedding.unsqueeze(1).expand(-1, top_k, -1).reshape(batch_size * top_k, -1)

        flat_offsets = self.offset_head(flat_context, flat_region_emb, flat_temporal)
        pred_offsets = flat_offsets.view(batch_size, top_k, 2)
        hypothesis_locations = torch.clamp(region_centers + pred_offsets * (1.0 / self.grid_size), 0.0, 1.0)

        flat_hypothesis_locations = hypothesis_locations.reshape(batch_size * top_k, 2)
        flat_base_logits = base_logits.reshape(batch_size * top_k, 1)
        score_inputs = [flat_context, flat_region_emb, flat_hypothesis_locations, flat_base_logits]
        if flat_temporal is not None:
            score_inputs.insert(2, flat_temporal)
        flat_score_features = torch.cat(score_inputs, dim=-1)
        learned_logits = self.hypothesis_score_head(flat_score_features).view(batch_size, top_k)
        mixture_logits = base_logits + learned_logits
        mixture_weights = F.softmax(mixture_logits, dim=-1)

        refine_inputs = [flat_context, flat_region_emb, flat_hypothesis_locations]
        if flat_temporal is not None:
            refine_inputs.insert(2, flat_temporal)
        flat_refine_features = torch.cat(refine_inputs, dim=-1)
        flat_refine_delta = torch.tanh(self.hypothesis_refine_head(flat_refine_features)) * 0.35
        refine_delta = flat_refine_delta.view(batch_size, top_k, 2) * (1.0 / self.grid_size)
        refined_hypothesis_locations = torch.clamp(hypothesis_locations + refine_delta, 0.0, 1.0)

        fused_location = (mixture_weights.unsqueeze(-1) * refined_hypothesis_locations).sum(dim=1)
        weighted_var = (
            mixture_weights.unsqueeze(-1) * (refined_hypothesis_locations - fused_location.unsqueeze(1)).pow(2)
        ).sum(dim=1)
        fusion_features = [context_embedding, fused_location, torch.sqrt(weighted_var + 1e-6)]
        if temporal_embedding is not None:
            fusion_features.insert(1, temporal_embedding)
        fusion_input = torch.cat(fusion_features, dim=-1)
        final_refine = torch.tanh(self.fusion_refine_head(fusion_input)) * (0.25 / self.grid_size)
        pred_location = torch.clamp(fused_location + final_refine, 0.0, 1.0)

        return (
            topk_indices,
            mixture_weights,
            pred_offsets,
            refined_hypothesis_locations,
            pred_location,
        )

    def forward(
        self,
        context_embedding: torch.Tensor,
        target_location: Optional[torch.Tensor] = None,
        temporal_features: Optional[torch.Tensor] = None,
    ) -> dict:
        temporal_embedding = self._encode_temporal(temporal_features)
        region_logits, region_probs = self.region_head(context_embedding, temporal_embedding)
        topk_indices, mixture_weights, pred_offsets, hypothesis_locations, pred_location = self._decode_hypotheses(
            context_embedding,
            region_probs,
            temporal_embedding,
        )

        outputs = {
            'region_logits': region_logits,
            'region_probs': region_probs,
            'hypothesis_indices': topk_indices,
            'hypothesis_weights': mixture_weights,
            'pred_offset': pred_offsets,
            'hypothesis_locations': hypothesis_locations,
            'pred_location': pred_location,
        }

        if target_location is not None:
            target_region = self._location_to_region(target_location)
            outputs['target_region'] = target_region

            hard_region_loss = self.region_head.compute_loss(region_logits, target_region)
            soft_region_targets = self._build_soft_region_targets(target_location)
            region_log_probs = F.log_softmax(region_logits, dim=-1)
            soft_region_loss = -(soft_region_targets * region_log_probs).sum(dim=-1).mean()
            region_loss = self.soft_region_weight * soft_region_loss + self.hard_region_weight * hard_region_loss

            fused_smooth_l1 = F.smooth_l1_loss(pred_location, target_location, beta=self.offset_head.beta)
            fused_euclidean = torch.norm(pred_location - target_location, dim=-1).mean()
            fused_loss = (1.0 - self.euclidean_loss_weight) * fused_smooth_l1 + self.euclidean_loss_weight * fused_euclidean

            target_expanded = target_location.unsqueeze(1).expand_as(hypothesis_locations)
            per_hyp_smooth_l1 = F.smooth_l1_loss(
                hypothesis_locations,
                target_expanded,
                beta=self.offset_head.beta,
                reduction='none',
            ).mean(dim=-1)
            per_hyp_euclidean = torch.norm(hypothesis_locations - target_expanded, dim=-1)
            per_hyp_loss = (
                (1.0 - self.euclidean_loss_weight) * per_hyp_smooth_l1
                + self.euclidean_loss_weight * per_hyp_euclidean
            )
            weighted_hyp_loss = (mixture_weights * per_hyp_loss).sum(dim=1).mean()
            best_hyp_loss = per_hyp_loss.min(dim=1).values.mean()

            outputs['region_loss'] = region_loss
            outputs['offset_loss'] = fused_loss
            outputs['hypothesis_loss'] = weighted_hyp_loss
            outputs['best_hypothesis_loss'] = best_hyp_loss
            outputs['fused_euclidean_loss'] = fused_euclidean
            outputs['spatial_loss'] = (
                self.lambda_region * region_loss
                + self.lambda_offset * fused_loss
                + self.lambda_hypothesis * weighted_hyp_loss
                + self.lambda_best * best_hyp_loss
            )

        return outputs

    def predict(
        self,
        context_embedding: torch.Tensor,
        num_samples: int = 1,
        temperature: float = 1.0,
        temporal_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if num_samples == 1:
            with torch.no_grad():
                outputs = self.forward(
                    context_embedding,
                    target_location=None,
                    temporal_features=temporal_features,
                )
                return outputs['pred_location'].unsqueeze(1)

        with torch.no_grad():
            temporal_embedding = self._encode_temporal(temporal_features)
            _, region_probs = self.region_head(context_embedding, temporal_embedding)
            topk_indices, topk_weights, _, hypothesis_locations, _ = self._decode_hypotheses(
                context_embedding,
                region_probs,
                temporal_embedding,
            )
            if temperature != 1.0:
                sample_logits = torch.log(topk_weights.clamp(min=1e-8)) / max(float(temperature), 1e-4)
                topk_weights = F.softmax(sample_logits, dim=-1)
            sample_choices = torch.multinomial(topk_weights, num_samples=num_samples, replacement=True)
            gather_idx = sample_choices.unsqueeze(-1).expand(-1, -1, 2)
            return torch.gather(hypothesis_locations, dim=1, index=gather_idx)
