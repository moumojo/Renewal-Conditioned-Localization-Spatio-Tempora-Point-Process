import torch
import torch.nn as nn
import torch.nn.functional as F

from models.hierarchical_spatial import HierarchicalSpatialPredictor
from models.spectral_renewal import SpectralRenewalEncoder, SpectralRenewalHead


class RCLSTPP(nn.Module):
    """Renewal-conditioned localization STPP for next-accident forecasting."""

    def __init__(
        self,
        continuous_dim=9,
        d_model=256,
        num_weather_conditions=128,
        dropout=0.1,
        lambda_time=1.0,
        lambda_score=1.0,
        lambda_reg=1.0,
        lambda_interval=10.0,
        lambda_duration=1.0,
        use_fourier_time=False,
        fourier_K=4,
        spatial_grid_size=16,
        spatial_hidden_dim=256,
        spatial_num_hypotheses=4,
        hypothesis_temperature=0.7,
        use_spatial_temporal_features=True,
        temporal_num_components=6,
        use_gap_features=True,
        interval_max=4.0,
        time_delta_scale=1.0,
    ):
        super().__init__()

        self.encoder = SpectralRenewalEncoder(
            continuous_dim=continuous_dim,
            d_model=d_model,
            dropout=dropout,
            num_weather_conditions=num_weather_conditions,
            fourier_K=fourier_K,
            use_fourier_time=use_fourier_time,
        )
        self.temporal_head = SpectralRenewalHead(
            d_model=d_model,
            hidden_dim=d_model,
            num_components=temporal_num_components,
            dropout=dropout,
            interval_max=interval_max,
        )

        self.spatial_temporal_feature_dim = 8 if use_spatial_temporal_features else 0
        self.spatial_loss_pred_mix = 0.7
        self.spatial_consistency_weight = 0.2
        self.spatial_model = HierarchicalSpatialPredictor(
            context_dim=d_model,
            hidden_dim=spatial_hidden_dim,
            grid_size=spatial_grid_size,
            dropout=dropout,
            lambda_region=1.0,
            lambda_offset=2.0,
            temporal_feature_dim=self.spatial_temporal_feature_dim,
            num_hypotheses=spatial_num_hypotheses,
            lambda_hypothesis=1.0,
            lambda_best=0.5,
            hypothesis_temperature=hypothesis_temperature,
        )

        self.time_delta_scale = max(float(time_delta_scale), 1e-6)
        self.use_gap_features = bool(use_gap_features)
        self.lambda_time = lambda_time
        self.lambda_score = lambda_score
        self.lambda_reg = lambda_reg
        self.lambda_interval = lambda_interval
        self.lambda_duration = lambda_duration

    @staticmethod
    def _last_event_time(event_times, seq_len):
        batch_idx = torch.arange(event_times.size(0), device=event_times.device)
        return event_times[batch_idx, (seq_len - 1).clamp(min=0)].unsqueeze(1)

    @staticmethod
    def _extract_last_temporal_features(batch, seq_len, batch_size, device, dtype):
        if "time_features" not in batch or batch["time_features"] is None:
            zeros = torch.zeros(batch_size, 1, device=device, dtype=dtype)
            return zeros, zeros
        time_features = batch["time_features"]
        batch_idx = torch.arange(batch_size, device=device)
        last_time_features = time_features[batch_idx, (seq_len - 1).clamp(min=0), :]
        return last_time_features[:, 1:2], last_time_features[:, 2:3]

    @staticmethod
    def _compute_gap_features(event_times, seq_len):
        batch_size, max_seq_len = event_times.shape
        device = event_times.device
        dtype = event_times.dtype
        if max_seq_len <= 1:
            return torch.zeros(batch_size, 3, device=device, dtype=dtype)

        gaps = event_times[:, 1:] - event_times[:, :-1]
        valid_gap_mask = (
            torch.arange(max_seq_len - 1, device=device).unsqueeze(0)
            < (seq_len - 1).clamp(min=0).unsqueeze(1)
        )
        gap_count = valid_gap_mask.sum(dim=1, keepdim=True).clamp(min=1)
        gap_mean = (gaps * valid_gap_mask).sum(dim=1, keepdim=True) / gap_count
        gap_var = (((gaps - gap_mean) ** 2) * valid_gap_mask).sum(dim=1, keepdim=True) / gap_count
        gap_std = torch.sqrt(gap_var + 1e-8)

        recent_gap = torch.zeros(batch_size, 1, device=device, dtype=dtype)
        valid_recent = seq_len > 1
        if valid_recent.any():
            batch_idx = torch.arange(batch_size, device=device)[valid_recent]
            recent_idx = (seq_len[valid_recent] - 2).clamp(min=0)
            recent_gap[valid_recent] = gaps[batch_idx, recent_idx].unsqueeze(1)

        return torch.cat([recent_gap, gap_mean, gap_std], dim=-1)

    def _build_spatial_temporal_features(
        self,
        anchor_time,
        next_time,
        last_hour,
        last_day_of_week,
        gap_features,
    ):
        interval = (next_time - anchor_time) * self.time_delta_scale
        return torch.cat(
            [
                anchor_time,
                next_time,
                interval,
                last_hour,
                last_day_of_week,
                gap_features,
            ],
            dim=-1,
        )

    def _predict_spatial(
        self,
        context_embedding,
        predicted_time,
        last_event_time,
        last_hour,
        last_day_of_week,
        gap_features,
    ):
        temporal_features = self._build_spatial_temporal_features(
            last_event_time,
            predicted_time,
            last_hour,
            last_day_of_week,
            gap_features,
        )
        spatial_outputs = self.spatial_model(
            context_embedding,
            target_location=None,
            temporal_features=temporal_features,
        )
        return spatial_outputs["pred_location"]

    def forward(self, batch, return_preds=False):
        continuous = batch["continuous"]
        categorical = batch["categorical"]
        seq_len = batch["seq_len"]
        attention_mask = batch["attention_mask"]
        target = batch["target"]

        batch_size = continuous.size(0)
        device = continuous.device
        event_times = continuous[:, :, 0]
        time_features = batch.get("time_features", None)
        _, context_embedding = self.encoder(
            continuous,
            categorical,
            seq_len,
            attention_mask,
            time_features=time_features,
            return_sequence=True,
        )

        true_location = torch.stack([target["next_lat"], target["next_lng"]], dim=1)
        true_next_time = target["next_time"].unsqueeze(1)

        last_event_time = self._last_event_time(event_times, seq_len)
        last_hour, last_day_of_week = self._extract_last_temporal_features(
            batch,
            seq_len,
            batch_size,
            device,
            continuous.dtype,
        )
        gap_features = self._compute_gap_features(event_times, seq_len) * self.time_delta_scale
        if not self.use_gap_features:
            gap_features = torch.zeros_like(gap_features)
        interval_true = ((true_next_time - last_event_time) * self.time_delta_scale).clamp(min=1e-6)

        temporal_outputs = self.temporal_head(
            context_embedding,
            last_event_time,
            last_hour,
            last_day_of_week,
            gap_features,
        )
        interval_pred = temporal_outputs["interval"]
        predicted_time = last_event_time + interval_pred / self.time_delta_scale

        true_temporal_features = self._build_spatial_temporal_features(
            last_event_time,
            true_next_time,
            last_hour,
            last_day_of_week,
            gap_features,
        )
        pred_temporal_features = self._build_spatial_temporal_features(
            last_event_time,
            predicted_time,
            last_hour,
            last_day_of_week,
            gap_features,
        )

        spatial_outputs_true = self.spatial_model(
            context_embedding,
            target_location=true_location,
            temporal_features=true_temporal_features,
        )
        spatial_outputs_pred = self.spatial_model(
            context_embedding,
            target_location=true_location,
            temporal_features=pred_temporal_features,
        )
        spatial_consistency_loss = F.smooth_l1_loss(
            spatial_outputs_pred["pred_location"],
            spatial_outputs_true["pred_location"].detach(),
            beta=0.05,
        )
        score_loss = (
            (1.0 - self.spatial_loss_pred_mix) * spatial_outputs_true["spatial_loss"]
            + self.spatial_loss_pred_mix * spatial_outputs_pred["spatial_loss"]
            + self.spatial_consistency_weight * spatial_consistency_loss
        )

        duration_true = target["next_duration"].unsqueeze(1)

        time_nll = self.temporal_head.nll(temporal_outputs, interval_true)
        int_loss = F.smooth_l1_loss(interval_pred, interval_true, beta=0.05)
        time_calibration_loss = self.temporal_head.calibration_loss(temporal_outputs, interval_true)
        dur_loss = F.smooth_l1_loss(temporal_outputs["duration"], duration_true, beta=0.05)
        interval_aux_loss = (
            0.35 * int_loss
            + 0.35 * time_calibration_loss
            + 0.05 * temporal_outputs["sigma"].mean()
        )
        reg_loss = dur_loss + int_loss + interval_aux_loss

        total_loss = (
            self.lambda_time * time_nll
            + self.lambda_score * score_loss
            + self.lambda_interval * int_loss
            + self.lambda_duration * dur_loss
            + self.lambda_reg * interval_aux_loss
        )

        outputs = {
            "loss": total_loss,
            "time_nll": time_nll,
            "next_event_time_nll": time_nll,
            "score_loss": score_loss,
            "reg_loss": reg_loss,
            "dur_loss": dur_loss,
            "int_loss": int_loss,
            "time_calibration_loss": time_calibration_loss,
            "interval_aux_loss": interval_aux_loss,
            "predicted_time": predicted_time,
            "spatial_consistency_loss": spatial_consistency_loss,
        }

        if return_preds:
            predicted_location = self._predict_spatial(
                context_embedding,
                predicted_time,
                last_event_time,
                last_hour,
                last_day_of_week,
                gap_features,
            )
            outputs.update(
                {
                    "predicted_location": torch.clamp(predicted_location, 0.0, 1.0),
                    "predicted_duration": temporal_outputs["duration"],
                }
            )

        return outputs

    def predict(self, batch):
        return self.forward(batch, return_preds=True)
