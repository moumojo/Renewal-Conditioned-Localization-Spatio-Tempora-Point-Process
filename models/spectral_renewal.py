import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierTimeEncoding(nn.Module):
    """Fourier encoding for relative time, hour and weekday."""

    def __init__(self, num_inputs=3, num_frequencies=4, hidden_dim=128, output_dim=128):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_frequencies = num_frequencies
        encoded_dim = num_inputs * num_frequencies * 2
        self.proj = nn.Sequential(
            nn.Linear(encoded_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, time_features):
        pieces = []
        for idx in range(self.num_inputs):
            value = time_features[..., idx : idx + 1]
            for power in range(self.num_frequencies):
                freq = (2 ** power) * math.pi
                pieces.append(torch.sin(freq * value))
                pieces.append(torch.cos(freq * value))
        return self.proj(torch.cat(pieces, dim=-1))


class SpectralRenewalEncoder(nn.Module):
    """
    Spectral-gated renewal encoder.

    This replaces the paper's masked self-attention context block with a causal
    recurrent state whose inputs are gated by accident attributes and Fourier
    temporal signals.
    """

    def __init__(
        self,
        continuous_dim=9,
        d_model=256,
        dropout=0.1,
        num_weather_conditions=128,
        fourier_K=4,
        use_fourier_time=False,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_fourier_time = use_fourier_time

        self.continuous_proj = nn.Sequential(
            nn.Linear(continuous_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.weather_embedding = nn.Embedding(num_weather_conditions, d_model)
        self.time_encoding = FourierTimeEncoding(
            num_inputs=3,
            num_frequencies=fourier_K,
            hidden_dim=d_model // 2,
            output_dim=d_model,
        )
        self.spectral_gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.Sigmoid(),
        )
        self.state_model = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            dropout=dropout,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, continuous, categorical, seq_len, attention_mask=None, time_features=None, return_sequence=False):
        batch_size, max_seq_len, _ = continuous.shape
        device = continuous.device

        weather = categorical[:, :, 0].clamp(0, self.weather_embedding.num_embeddings - 1)

        continuous_embedding = self.continuous_proj(continuous)
        categorical_embedding = self.weather_embedding(weather)

        if self.use_fourier_time and time_features is not None:
            time_embedding = self.time_encoding(time_features)
        else:
            time_embedding = torch.zeros_like(continuous_embedding)

        gate = self.spectral_gate(torch.cat([continuous_embedding, categorical_embedding, time_embedding], dim=-1))
        sequence_input = gate * continuous_embedding + (1.0 - gate) * (categorical_embedding + time_embedding)
        sequence_input = self.dropout(sequence_input)

        lengths = seq_len.detach().cpu().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(sequence_input, lengths, batch_first=True, enforce_sorted=False)
        packed_output, _ = self.state_model(packed)
        sequence_output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=max_seq_len,
        )
        sequence_output = self.output_norm(sequence_output)

        if attention_mask is not None:
            sequence_output = sequence_output * attention_mask.unsqueeze(-1).to(sequence_output.dtype)

        last_idx = (seq_len - 1).clamp(min=0)
        batch_idx = torch.arange(batch_size, device=device)
        context = sequence_output[batch_idx, last_idx]

        if return_sequence:
            return sequence_output, context
        return context


class SpectralRenewalHead(nn.Module):
    """
    Next-event head with a lognormal mixture renewal distribution.

    It directly optimizes next-event time NLL and keeps a calibrated point
    interval path for MAE-oriented spatial conditioning.
    """

    def __init__(self, d_model=256, hidden_dim=256, num_components=4, dropout=0.1, interval_max=4.0):
        super().__init__()
        self.num_components = num_components
        self.interval_max = float(max(interval_max, 1.0))
        input_dim = d_model + 1 + 2 + 3
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.mixture_logits = nn.Linear(hidden_dim, num_components)
        self.log_mu = nn.Linear(hidden_dim, num_components)
        self.log_sigma = nn.Linear(hidden_dim, num_components)
        self.interval_point = nn.Linear(hidden_dim, 1)
        self.interval_gate = nn.Linear(hidden_dim, 3)
        self.duration_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, context, last_event_time, last_hour, last_day_of_week, gap_features):
        x = torch.cat([context, last_event_time, last_hour, last_day_of_week, gap_features], dim=-1)
        h = self.backbone(x)
        logits = self.mixture_logits(h)
        mu = self.log_mu(h).clamp(min=-8.0, max=4.0)
        sigma = (F.softplus(self.log_sigma(h)) + 1e-4).clamp(max=3.0)
        weights = F.softmax(logits, dim=-1)
        component_mean = torch.exp(mu + 0.5 * sigma.pow(2))
        mixture_mean = torch.sum(weights * component_mean, dim=-1, keepdim=True)
        mixture_median = torch.sum(weights * torch.exp(mu), dim=-1, keepdim=True)
        direct_interval = F.softplus(self.interval_point(h)) + 1e-6
        point_candidates = torch.cat([mixture_mean, mixture_median, direct_interval], dim=-1)
        point_weights = F.softmax(self.interval_gate(h), dim=-1)
        interval = torch.sum(point_weights * point_candidates, dim=-1, keepdim=True)
        interval = interval.clamp(min=1e-6, max=self.interval_max)
        return {
            "interval": interval,
            "mixture_mean_interval": mixture_mean.clamp(min=1e-6, max=self.interval_max),
            "mixture_median_interval": mixture_median.clamp(min=1e-6, max=self.interval_max),
            "direct_interval": direct_interval.clamp(min=1e-6, max=self.interval_max),
            "interval_point_weights": point_weights,
            "duration": F.softplus(self.duration_head(h)),
            "mixture_logits": logits,
            "mu": mu,
            "sigma": sigma,
        }

    def nll(self, outputs, interval_true):
        interval_true = interval_true.clamp(min=1e-6)
        log_target = torch.log(interval_true)
        mu = outputs["mu"]
        sigma = outputs["sigma"]
        log_pdf = (
            -torch.log(interval_true)
            -torch.log(sigma)
            -0.5 * math.log(2.0 * math.pi)
            -0.5 * ((log_target - mu) / sigma).pow(2)
        )
        log_mix = F.log_softmax(outputs["mixture_logits"], dim=-1) + log_pdf
        return -torch.logsumexp(log_mix, dim=-1).mean()

    def calibration_loss(self, outputs, interval_true):
        interval_true = interval_true.clamp(min=1e-6)
        log_true = torch.log(interval_true)
        log_point = torch.log(outputs["interval"].clamp(min=1e-6))
        log_mean = torch.log(outputs["mixture_mean_interval"].clamp(min=1e-6))
        log_median = torch.log(outputs["mixture_median_interval"].clamp(min=1e-6))
        point_loss = F.smooth_l1_loss(log_point, log_true, beta=0.1)
        mean_loss = F.smooth_l1_loss(log_mean, log_true, beta=0.1)
        median_loss = F.smooth_l1_loss(log_median, log_true, beta=0.1)
        return 0.5 * point_loss + 0.25 * mean_loss + 0.25 * median_loss
