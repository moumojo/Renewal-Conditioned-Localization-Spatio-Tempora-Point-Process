"""
Evaluate RCL-STPP on the chronological New York test split.

This version is intentionally aligned with train.py so that:
1. the same city-specific processed data are loaded,
2. the same TCMH + temporal-head configuration is instantiated,
3. checkpoint loading is strict and reproducible,
4. metrics are reported on the test split.
"""

import argparse
import os

import numpy as np
import torch
from tqdm import tqdm

from data.dataset import create_dataloaders, load_preprocessed_data, load_scalers
from data.utm_utils import utm_to_latlon_batch
from models.rcl_stpp import RCLSTPP


def int_flag_to_bool(value):
    return bool(int(value))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RCL-STPP on New York")
    parser.add_argument("--checkpoint", type=str, required=True, help="checkpoint path")
    parser.add_argument("--city", default="NY", choices=["NY"])

    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_data_dir = os.path.join(script_dir, "data", "processed")

    parser.add_argument("--data_dir", type=str, default=default_data_dir, help="processed data directory")
    parser.add_argument("--batch_size", type=int, default=128, help="batch size")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers; use 0 on Windows")

    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--spatial_grid_size", type=int, default=16)
    parser.add_argument("--spatial_hidden_dim", type=int, default=256)
    parser.add_argument("--spatial_num_hypotheses", type=int, default=4)
    parser.add_argument("--hypothesis_temperature", type=float, default=0.7)
    parser.add_argument("--use_spatial_temporal_features", type=int, choices=[0, 1], default=1)
    parser.add_argument("--use_fourier_time", type=int, choices=[0, 1], default=0)
    parser.add_argument("--temporal_num_components", type=int, default=6)
    parser.add_argument("--use_gap_features", type=int, choices=[0, 1], default=1)
    parser.add_argument("--lambda_time", type=float, default=1.0)
    parser.add_argument("--lambda_score", type=float, default=1.0)
    parser.add_argument("--lambda_reg", type=float, default=1.0)
    parser.add_argument("--lambda_interval", type=float, default=10.0)
    parser.add_argument("--lambda_duration", type=float, default=1.0)
    parser.add_argument("--interval_max", type=float, default=4.0)
    return parser.parse_args()


def build_model_config(args):
    return {
        "continuous_dim": 9,
        "d_model": args.d_model,
        "lambda_time": args.lambda_time,
        "lambda_score": args.lambda_score,
        "lambda_reg": args.lambda_reg,
        "lambda_interval": args.lambda_interval,
        "lambda_duration": args.lambda_duration,
        "use_fourier_time": int_flag_to_bool(args.use_fourier_time),
        "fourier_K": 4,
        "spatial_grid_size": args.spatial_grid_size,
        "spatial_hidden_dim": args.spatial_hidden_dim,
        "spatial_num_hypotheses": args.spatial_num_hypotheses,
        "hypothesis_temperature": args.hypothesis_temperature,
        "use_spatial_temporal_features": int_flag_to_bool(args.use_spatial_temporal_features),
        "temporal_num_components": args.temporal_num_components,
        "use_gap_features": int_flag_to_bool(args.use_gap_features),
        "interval_max": args.interval_max,
        "time_delta_scale": getattr(args, "time_delta_scale", 1.0),
    }


def sanitize_model_config(model_config):
    sanitized = dict(model_config)

    if "hsp_grid_size" in sanitized and "spatial_grid_size" not in sanitized:
        sanitized["spatial_grid_size"] = sanitized.pop("hsp_grid_size")
    if "hsp_hidden_dim" in sanitized and "spatial_hidden_dim" not in sanitized:
        sanitized["spatial_hidden_dim"] = sanitized.pop("hsp_hidden_dim")

    for unused_key in [
        "diffusion_hidden_dim",
        "diffusion_steps",
        "use_conditional_flow",
        "use_hsp",
        "flow_num_flows",
        "flow_hidden_dim",
        "use_gmm_interval",
        "num_gmm_components",
        "mae_focus",
        "mae_only_mode",
        "mae_quantile_mix",
        "use_tail_lift",
        "use_robust_time_prior",
        "time_prior_residual_scale",
        "time_prior_trainable",
        "time_prior_init",
        "categorical_dim",
        "n_heads",
        "d_ff",
        "mc_samples",
        "time_scale_init",
        "use_log_interval",
        "use_fourier_dt",
        "fourier_freqs",
        "use_fractal_memory",
        "fractal_hidden_dim",
    ]:
        sanitized.pop(unused_key, None)

    return sanitized


def build_model(args):
    return RCLSTPP(**sanitize_model_config(build_model_config(args)))


def move_batch_to_device(batch, device):
    batch["continuous"] = batch["continuous"].to(device, non_blocking=True)
    batch["categorical"] = batch["categorical"].to(device, non_blocking=True)
    batch["seq_len"] = batch["seq_len"].to(device, non_blocking=True)
    batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)
    if "time_features" in batch:
        batch["time_features"] = batch["time_features"].to(device, non_blocking=True)
    batch["target"]["next_time"] = batch["target"]["next_time"].to(device, non_blocking=True)
    batch["target"]["next_lat"] = batch["target"]["next_lat"].to(device, non_blocking=True)
    batch["target"]["next_lng"] = batch["target"]["next_lng"].to(device, non_blocking=True)
    batch["target"]["next_duration"] = batch["target"]["next_duration"].to(device, non_blocking=True)
    return batch


def compute_time_metrics(pred_times, true_times, scalers):
    time_label_mode = scalers.get("time_label_mode", "window7_relative")
    mae_normalized = float(np.mean(np.abs(pred_times - true_times)))

    if time_label_mode == "global_relative_time_minmax":
        time_span = scalers["Relative_Time_max"] - scalers["Relative_Time_min"]
        mae_days = float(mae_normalized * time_span)
        return {
            "time_mae": mae_normalized,
            "time_mae_normalized": mae_normalized,
            "time_mae_days": mae_days,
            "time_mae_window7_norm": float(mae_days / 7.0),
        }

    mae_days = float(mae_normalized * 7.0)
    return {
        "time_mae": mae_days,
        "time_mae_normalized": mae_normalized,
        "time_mae_days": mae_days,
        "time_mae_window7_norm": mae_normalized,
    }


def denorm_locations(pred_location, scalers):
    utm_converter = scalers.get("utm_converter")
    if utm_converter is not None:
        x_min = utm_converter.x_min
        x_max = utm_converter.x_max
        y_min = utm_converter.y_min
        y_max = utm_converter.y_max
        pred_x = pred_location[:, 0] * (x_max - x_min) + x_min
        pred_y = pred_location[:, 1] * (y_max - y_min) + y_min
        pred_lat, pred_lng = utm_to_latlon_batch(pred_x.cpu(), pred_y.cpu(), utm_converter)
        return torch.stack([pred_lat, pred_lng], dim=1)

    lat_min = scalers.get("Start_Lat_min", 0.0)
    lat_max = scalers.get("Start_Lat_max", 1.0)
    lng_min = scalers.get("Start_Lng_min", 0.0)
    lng_max = scalers.get("Start_Lng_max", 1.0)
    pred_lat = pred_location[:, 0] * (lat_max - lat_min) + lat_min
    pred_lng = pred_location[:, 1] * (lng_max - lng_min) + lng_min
    return torch.stack([pred_lat, pred_lng], dim=1)


def normalize_locations_from_raw(raw_locations, scalers):
    lat_min = scalers["Start_Lat_min"]
    lat_max = scalers["Start_Lat_max"]
    lng_min = scalers["Start_Lng_min"]
    lng_max = scalers["Start_Lng_max"]

    lat_denom = max(lat_max - lat_min, 1e-8)
    lng_denom = max(lng_max - lng_min, 1e-8)

    norm_lat = (raw_locations[:, 0] - lat_min) / lat_denom
    norm_lng = (raw_locations[:, 1] - lng_min) / lng_denom
    return np.stack([norm_lat, norm_lng], axis=1)


def compute_space_metrics(pred_locations_raw, true_locations_raw, scalers):
    pred_locations_norm = normalize_locations_from_raw(pred_locations_raw, scalers)
    true_locations_norm = normalize_locations_from_raw(true_locations_raw, scalers)

    ed_normalized = float(
        np.sqrt(
            (pred_locations_norm[:, 0] - true_locations_norm[:, 0]) ** 2
            + (pred_locations_norm[:, 1] - true_locations_norm[:, 1]) ** 2
        ).mean()
    )
    ed_degrees = float(
        np.sqrt(
            (pred_locations_raw[:, 0] - true_locations_raw[:, 0]) ** 2
            + (pred_locations_raw[:, 1] - true_locations_raw[:, 1]) ** 2
        ).mean()
    )

    return {
        "space_ed": ed_degrees,
        "space_ed_normalized": ed_normalized,
        "space_ed_degrees": ed_degrees,
    }


def evaluate(model, test_loader, device, scalers):
    model.eval()

    all_pred_times = []
    all_true_times = []
    all_pred_locations = []
    all_true_locations = []
    all_time_nll = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Test"):
            batch = move_batch_to_device(batch, device)

            outputs = model(batch, return_preds=True)
            pred_times = outputs["predicted_time"].squeeze(1)
            true_times = batch["target"]["next_time"]
            pred_locations = denorm_locations(outputs["predicted_location"], scalers)
            true_locations = torch.stack(
                [batch["target"]["next_lat_raw"], batch["target"]["next_lng_raw"]], dim=1
            )

            all_pred_times.append(pred_times.cpu())
            all_true_times.append(true_times.cpu())
            all_pred_locations.append(pred_locations.cpu())
            all_true_locations.append(true_locations.cpu())
            all_time_nll.append(outputs["time_nll"].item())

    pred_times = torch.cat(all_pred_times).numpy()
    true_times = torch.cat(all_true_times).numpy()
    pred_locations = torch.cat(all_pred_locations).numpy()
    true_locations = torch.cat(all_true_locations).numpy()

    time_metrics = compute_time_metrics(pred_times, true_times, scalers)
    space_metrics = compute_space_metrics(pred_locations, true_locations, scalers)

    metrics = {
        "time_nll": float(np.mean(all_time_nll)),
        "space_nll": None,
        "time_mae": time_metrics["time_mae"],
        "time_mae_normalized": time_metrics["time_mae_normalized"],
        "time_mae_days": time_metrics["time_mae_days"],
        "time_mae_window7_norm": time_metrics["time_mae_window7_norm"],
        "space_ed": space_metrics["space_ed"],
        "space_ed_normalized": space_metrics["space_ed_normalized"],
        "space_ed_degrees": space_metrics["space_ed_degrees"],
        "num_test_samples": int(len(true_times)),
    }
    return metrics


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")
    print(f"City: {args.city}")
    print(f"[SOURCE] evaluate.py: {os.path.abspath(__file__)}")

    print("\nLoading data...")
    scalers = load_scalers(args.data_dir, city=args.city)
    if scalers.get("time_label_mode") == "global_relative_time_minmax":
        args.time_delta_scale = max(
            (scalers["Relative_Time_max"] - scalers["Relative_Time_min"]) / 7.0,
            1.0,
        )
    else:
        args.time_delta_scale = 1.0
    print(f"Loaded scalers: {list(scalers.keys())}")
    print(f"Temporal delta scale: {args.time_delta_scale:.6f}")

    utm_converter = scalers.get("utm_converter", None)
    if utm_converter is not None:
        print(f"UTM enabled: {utm_converter.zone_code}")
    else:
        print("UTM disabled")

    train_data, val_data, test_data = load_preprocessed_data(args.data_dir, city=args.city)
    _, _, test_loader = create_dataloaders(
        train_data,
        val_data,
        test_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        utm_converter=utm_converter,
    )

    print(f"\nLoading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    checkpoint_model_config = checkpoint.get("model_config")
    if checkpoint_model_config:
        checkpoint_model_config = sanitize_model_config(checkpoint_model_config)
        checkpoint_model_config["time_delta_scale"] = args.time_delta_scale
        print("Using model_config from checkpoint for evaluation.")
        model = RCLSTPP(**checkpoint_model_config)
    else:
        print("\nBuilding model from CLI args...")
        model = build_model(args)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    print("Checkpoint info:")
    print(f"  epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  best_val_loss: {checkpoint.get('best_val_loss', 'N/A')}")

    metrics = evaluate(model, test_loader, device, scalers)

    print("\n" + "=" * 60)
    print("Test Metrics")
    print("=" * 60)
    print(f"Samples:      {metrics['num_test_samples']}")
    print(f"Time NLL:     {metrics['time_nll']:.6f}")
    print("Spatial NLL:  N/A (TCMH)")
    print(f"Time MAE:     {metrics['time_mae']:.6f}")
    print(f"Spatial ED:   {metrics['space_ed']:.6f}")
    print(f"Time MAE(d):  {metrics['time_mae_days']:.6f}")
    print(f"Time MAE(7d): {metrics['time_mae_window7_norm']:.6f}")
    print(f"Spatial ED°:  {metrics['space_ed_degrees']:.6f}")
    print(f"Spatial EDn:  {metrics['space_ed_normalized']:.6f}")


if __name__ == "__main__":
    main()
