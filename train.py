import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse
from tqdm import tqdm
import numpy as np

from models.rcl_stpp import RCLSTPP
from data.dataset import load_preprocessed_data, create_dataloaders
import models.rcl_stpp as rcl_stpp_module


def int_flag_to_bool(value):
    return bool(int(value))


def build_model_config(args, time_delta_scale):
    return {
        'continuous_dim': 9,
        'd_model': args.d_model,
        'lambda_time': args.lambda_time,
        'lambda_score': args.lambda_score,
        'lambda_reg': args.lambda_reg,
        'lambda_interval': args.lambda_interval,
        'lambda_duration': args.lambda_duration,
        'use_fourier_time': int_flag_to_bool(args.use_fourier_time),
        'fourier_K': 4,
        'spatial_grid_size': args.spatial_grid_size,
        'spatial_hidden_dim': args.spatial_hidden_dim,
        'spatial_num_hypotheses': args.spatial_num_hypotheses,
        'hypothesis_temperature': args.hypothesis_temperature,
        'use_spatial_temporal_features': int_flag_to_bool(args.use_spatial_temporal_features),
        'temporal_num_components': args.temporal_num_components,
        'use_gap_features': int_flag_to_bool(args.use_gap_features),
        'interval_max': args.interval_max,
        'time_delta_scale': time_delta_scale,
    }


class Trainer:
    """Trainer for RCL-STPP."""

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        args,
        scalers=None,
        utm_converter=None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.args = args
        self.scalers = scalers or {}
        self.utm_converter = utm_converter  

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.epochs,
            eta_min=args.lr * 0.1,
        )

        self.writer = None

        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.early_stop_counter = 0

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        print(f"训练设备: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    def train_epoch(self):
        """跑一轮训练。"""
        self.model.train()

        total_loss = 0
        total_time_nll = 0
        total_score_loss = 0
        total_reg_loss = 0
        total_dur_loss = 0
        total_int_loss = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}/{self.args.epochs}")

        for batch_idx, batch in enumerate(pbar):
            batch = self._move_batch_to_device(batch)

            self.optimizer.zero_grad()
            outputs = self.model(batch, return_preds=False)

            loss = outputs['loss']
            time_nll = outputs['time_nll']
            score_loss = outputs['score_loss']
            reg_loss = outputs['reg_loss']
            dur_loss = outputs.get('dur_loss', torch.tensor(0.0))
            int_loss = outputs.get('int_loss', torch.tensor(0.0))
            interval_aux_loss = outputs.get('interval_aux_loss', torch.tensor(0.0))

            self._validate_regression_losses(dur_loss, int_loss, prefix=f"train epoch={self.current_epoch + 1} batch={batch_idx}")

            loss.backward()

            if self.args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)

            self.optimizer.step()

            total_loss += loss.item()
            total_time_nll += time_nll.item()
            total_score_loss += score_loss.item()
            total_reg_loss += reg_loss.item()
            total_dur_loss += dur_loss.item()
            total_int_loss += int_loss.item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'time_nll': f'{time_nll.item():.4f}',
                'score': f'{score_loss.item():.4f}',
            })

        num_batches = len(self.train_loader)
        avg_loss = total_loss / num_batches
        avg_time_nll = total_time_nll / num_batches
        avg_score_loss = total_score_loss / num_batches
        avg_reg_loss = total_reg_loss / num_batches
        avg_dur_loss = total_dur_loss / num_batches
        avg_int_loss = total_int_loss / num_batches

        return {
            'loss': avg_loss,
            'time_nll': avg_time_nll,
            'score_loss': avg_score_loss,
            'reg_loss': avg_reg_loss,
            'dur_loss': avg_dur_loss,
            'int_loss': avg_int_loss,
        }

    def validate(self, epoch=0):
        """计算验证集上的时间和空间指标。"""
        self.model.eval()

        city_metrics = {
            'time_nll': {},
            'time_mae': {},
            'space_ed': {},
            'space_nll': {},
        }

        total_loss = 0
        total_time_nll = 0
        total_score_loss = 0
        total_reg_loss = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                cities = batch.get('cities', ['Unknown'] * batch['continuous'].size(0))

                batch = self._move_batch_to_device(batch)

                outputs = self.model(batch, return_preds=False)
                loss = outputs['loss']
                time_nll = outputs['time_nll']
                score_loss = outputs['score_loss']
                reg_loss = outputs['reg_loss']
                dur_loss = outputs.get('dur_loss', torch.tensor(0.0))
                int_loss = outputs.get('int_loss', torch.tensor(0.0))
                interval_aux_loss = outputs.get('interval_aux_loss', torch.tensor(0.0))

                self._validate_regression_losses(dur_loss, int_loss, prefix=f"val epoch={epoch + 1}")

                total_loss += loss.item()
                total_time_nll += time_nll.item()
                total_score_loss += score_loss.item()
                total_reg_loss += reg_loss.item()

                batch_size = batch['continuous'].size(0)
                for i in range(batch_size):
                    city = cities[i]
                    if city not in city_metrics['time_nll']:
                        city_metrics['time_nll'][city] = []
                        city_metrics['time_mae'][city] = []
                        city_metrics['space_ed'][city] = []
                        city_metrics['space_nll'][city] = []

                    city_metrics['time_nll'][city].append(time_nll.item())

        num_batches = len(self.val_loader)
        avg_loss = total_loss / num_batches
        avg_time_nll = total_time_nll / num_batches
        avg_score_loss = total_score_loss / num_batches
        avg_reg_loss = total_reg_loss / num_batches

        compute_mae_ed = True

        if compute_mae_ed:
            pred_times_list = []
            true_times_list = []
            pred_locations_list = []
            true_locations_list = []
            cities_list = []

            with torch.no_grad():
                for batch in tqdm(self.val_loader, desc="Computing MAE/ED"):
                    cities = batch.get('cities', ['Unknown'] * batch['continuous'].size(0))
                    batch = self._move_batch_to_device(batch)

                    predictions = self.model.predict(batch)
                    pred_time = predictions['predicted_time'].squeeze(1)
                    pred_location = predictions['predicted_location']  # 归一化坐标

                    true_time = batch['target']['next_time']
                    true_lat = batch['target']['next_lat_raw']  # 原始坐标
                    true_lng = batch['target']['next_lng_raw']
                    true_location = torch.stack([true_lat, true_lng], dim=1)

                    pred_times_list.append(pred_time.cpu())
                    true_times_list.append(true_time.cpu())

                    if self.utm_converter is not None:
                        from data.utm_utils import utm_to_latlon_batch

                        x_min = self.utm_converter.x_min if hasattr(self.utm_converter, 'x_min') else 0
                        x_max = self.utm_converter.x_max if hasattr(self.utm_converter, 'x_max') else 1
                        y_min = self.utm_converter.y_min if hasattr(self.utm_converter, 'y_min') else 0
                        y_max = self.utm_converter.y_max if hasattr(self.utm_converter, 'y_max') else 1

                        pred_x = pred_location[:, 0] * (x_max - x_min) + x_min
                        pred_y = pred_location[:, 1] * (y_max - y_min) + y_min

                        pred_lat_denorm, pred_lng_denorm = utm_to_latlon_batch(
                            pred_x.cpu(), pred_y.cpu(), self.utm_converter
                        )
                        pred_location_denorm = torch.stack([pred_lat_denorm, pred_lng_denorm], dim=1)
                    else:
                        lat_min = self.scalers.get('Start_Lat_min', 0)
                        lat_max = self.scalers.get('Start_Lat_max', 1)
                        lng_min = self.scalers.get('Start_Lng_min', 0)
                        lng_max = self.scalers.get('Start_Lng_max', 1)

                        pred_lat_denorm = pred_location[:, 0] * (lat_max - lat_min) + lat_min
                        pred_lng_denorm = pred_location[:, 1] * (lng_max - lng_min) + lng_min
                        pred_location_denorm = torch.stack([pred_lat_denorm, pred_lng_denorm], dim=1)

                    pred_locations_list.append(pred_location_denorm.cpu())
                    true_locations_list.append(true_location.cpu())
                    cities_list.extend(cities)

            pred_times = torch.cat(pred_times_list).numpy()
            true_times = torch.cat(true_times_list).numpy()
            pred_locations = torch.cat(pred_locations_list).numpy()
            true_locations = torch.cat(true_locations_list).numpy()

            # 时间在七天窗口内做过归一化，这里换回天。
            time_label_mode = self.scalers.get('time_label_mode', 'window7_relative')
            time_mae_normalized = np.mean(np.abs(pred_times - true_times))
            window_time_mae_days = np.mean(np.abs(pred_times - true_times) * 7.0) if time_label_mode == 'window7_relative' else None
            if time_label_mode == 'global_relative_time_minmax' and 'Relative_Time_min' in self.scalers and 'Relative_Time_max' in self.scalers:
                time_min = self.scalers['Relative_Time_min']
                time_max = self.scalers['Relative_Time_max']
                time_span = time_max - time_min
                pred_times_denorm = pred_times * time_span + time_min
                true_times_denorm = true_times * time_span + time_min
                time_abs_errors_days = np.abs(pred_times_denorm - true_times_denorm)
                time_mae_days = np.mean(time_abs_errors_days)
            else:
                pred_times_denorm = None
                true_times_denorm = None
                time_abs_errors_days = np.abs(pred_times - true_times) * 7.0 if window_time_mae_days is not None else None
                time_mae_days = window_time_mae_days
            time_mae_window7_norm = time_mae_days / 7.0 if time_mae_days is not None else None
            time_mae = time_mae_normalized if time_label_mode == 'global_relative_time_minmax' else window_time_mae_days

            pred_locations_norm = self._normalize_locations_from_raw(pred_locations, self.scalers)
            true_locations_norm = self._normalize_locations_from_raw(true_locations, self.scalers)
            space_ed_degrees = np.sqrt(
                (pred_locations[:, 0] - true_locations[:, 0]) ** 2 +
                (pred_locations[:, 1] - true_locations[:, 1]) ** 2
            ).mean()
            space_ed_normalized = np.sqrt(
                (pred_locations_norm[:, 0] - true_locations_norm[:, 0]) ** 2 +
                (pred_locations_norm[:, 1] - true_locations_norm[:, 1]) ** 2
            ).mean()
            space_ed = space_ed_degrees

            for city in city_metrics['time_nll'].keys():
                city_mask = np.array(cities_list) == city
                if city_mask.sum() > 0:
                    city_time_mae_normalized = np.mean(np.abs(pred_times[city_mask] - true_times[city_mask]))
                    city_time_mae_days = (
                        np.mean(np.abs(pred_times_denorm[city_mask] - true_times_denorm[city_mask]))
                        if time_label_mode == 'global_relative_time_minmax'
                        else np.mean(np.abs(pred_times[city_mask] - true_times[city_mask]) * 7.0)
                    )
                    city_pred_locations_norm = self._normalize_locations_from_raw(pred_locations[city_mask], self.scalers)
                    city_true_locations_norm = self._normalize_locations_from_raw(true_locations[city_mask], self.scalers)
                    city_metrics['time_mae'][city] = (
                        city_time_mae_normalized if time_label_mode == 'global_relative_time_minmax' else city_time_mae_days
                    )
                    city_metrics.setdefault('time_mae_normalized', {})[city] = city_time_mae_normalized
                    city_metrics.setdefault('time_mae_days', {})[city] = city_time_mae_days
                    city_metrics.setdefault('time_mae_window7_norm', {})[city] = (
                        city_time_mae_days / 7.0 if city_time_mae_days is not None else None
                    )
                    city_metrics.setdefault('window_time_mae_days', {})[city] = (
                        np.mean(np.abs(pred_times[city_mask] - true_times[city_mask]) * 7.0)
                        if time_label_mode == 'window7_relative' else None
                    )
                    city_metrics.setdefault('space_ed_normalized', {})[city] = np.sqrt(
                        (city_pred_locations_norm[:, 0] - city_true_locations_norm[:, 0]) ** 2 +
                        (city_pred_locations_norm[:, 1] - city_true_locations_norm[:, 1]) ** 2
                    ).mean()
                    city_metrics.setdefault('space_ed_degrees', {})[city] = np.sqrt(
                        (pred_locations[city_mask, 0] - true_locations[city_mask, 0]) ** 2 +
                        (pred_locations[city_mask, 1] - true_locations[city_mask, 1]) ** 2
                    ).mean()
                    city_metrics['space_ed'][city] = city_metrics['space_ed_degrees'][city]
        else:
            time_mae = None
            space_ed = None
            time_mae_normalized = None
            time_mae_days = None
            time_mae_window7_norm = None
            space_ed_degrees = None
            space_ed_normalized = None
            for city in city_metrics['time_nll'].keys():
                city_metrics['time_mae'][city] = None
                city_metrics.setdefault('time_mae_normalized', {})[city] = None
                city_metrics.setdefault('time_mae_days', {})[city] = None
                city_metrics.setdefault('time_mae_window7_norm', {})[city] = None
                city_metrics.setdefault('window_time_mae_days', {})[city] = None
                city_metrics['space_ed'][city] = None
                city_metrics.setdefault('space_ed_degrees', {})[city] = None
                city_metrics.setdefault('space_ed_normalized', {})[city] = None

        city_avg_metrics = {}
        for city in city_metrics['time_nll'].keys():
            city_avg_metrics[city] = {
                'time_nll': np.mean(city_metrics['time_nll'][city]) if city_metrics['time_nll'][city] else 0,
                'space_nll': np.mean(city_metrics['space_nll'][city]) if city_metrics['space_nll'][city] else None,
                'time_mae': city_metrics['time_mae'][city],
                'time_mae_normalized': city_metrics['time_mae_normalized'][city],
                'time_mae_days': city_metrics['time_mae_days'][city],
                'time_mae_window7_norm': city_metrics['time_mae_window7_norm'][city],
                'window_time_mae_days': city_metrics['window_time_mae_days'][city],
                'space_ed': city_metrics['space_ed'][city],
                'space_ed_degrees': city_metrics['space_ed_degrees'][city],
                'space_ed_normalized': city_metrics['space_ed_normalized'][city],
            }

        all_space_nll = []
        for city_nlls in city_metrics['space_nll'].values():
            all_space_nll.extend(city_nlls)
        avg_space_nll = np.mean(all_space_nll) if all_space_nll else None

        return {
            'loss': avg_loss,
            'time_nll': avg_time_nll,
            'space_nll': avg_space_nll,
            'time_mae': time_mae,
            'time_mae_normalized': time_mae_normalized if compute_mae_ed else None,
            'time_mae_days': time_mae_days if compute_mae_ed else None,
            'time_mae_window7_norm': time_mae_window7_norm if compute_mae_ed else None,
            'window_time_mae_days': window_time_mae_days if compute_mae_ed else None,
            'space_ed': space_ed,
            'space_ed_degrees': space_ed_degrees if compute_mae_ed else None,
            'space_ed_normalized': space_ed_normalized if compute_mae_ed else None,
            'score_loss': avg_score_loss,
            'reg_loss': avg_reg_loss,
            'city_metrics': city_avg_metrics,
        }

    def train(self):
        """跑完训练和验证流程。"""
        print("开始训练...")
        print(f"训练样本: {len(self.train_loader.dataset)}")
        print(f"验证样本: {len(self.val_loader.dataset)}")
        print(f"批次大小: {self.args.batch_size}")
        print(f"学习率: {self.args.lr}")
        print(f"训练轮数: {self.args.epochs}")
        print("-" * 50)

        for epoch in range(self.args.epochs):
            self.current_epoch = epoch

            train_metrics = self.train_epoch()

            val_metrics = self.validate(epoch)

            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']

            self._log_metrics(train_metrics, val_metrics, current_lr)

            print(f"\nEpoch {epoch + 1}/{self.args.epochs}")
            print(f"训练 - Loss: {train_metrics['loss']:.4f}, "
                  f"Time_NLL: {train_metrics['time_nll']:.4f}, "
                  f"Reg: {train_metrics['reg_loss']:.4f}, "
                  f"Int_Loss: {train_metrics['int_loss']:.4f}, "
                  f"Score: {train_metrics['score_loss']:.4f}")

            if (epoch + 1) % 1 == 0 or epoch == self.args.epochs - 1:
                space_nll_str = f"{val_metrics['space_nll']:.4f}" if val_metrics['space_nll'] is not None else "N/A"
                time_mae_str = f"{val_metrics['time_mae']:.4f}" if val_metrics['time_mae'] is not None else "N/A"
                space_ed_str = f"{val_metrics['space_ed']:.4f}" if val_metrics['space_ed'] is not None else "N/A"
                time_mae_days_str = f"{val_metrics['time_mae_days']:.4f}" if val_metrics.get('time_mae_days') is not None else "N/A"
                time_mae_7d_str = f"{val_metrics['time_mae_window7_norm']:.4f}" if val_metrics.get('time_mae_window7_norm') is not None else "N/A"
                space_ed_norm_str = f"{val_metrics['space_ed_normalized']:.4f}" if val_metrics.get('space_ed_normalized') is not None else "N/A"
                print(f"验证 - Loss: {val_metrics['loss']:.4f}, "
                      f"Spatial_NLL: {space_nll_str}, "
                      f"Time_NLL: {val_metrics['time_nll']:.4f}, "
                      f"Spatial_ED: {space_ed_str}, "
                      f"Time_MAE: {time_mae_str}")

                if 'city_metrics' in val_metrics and val_metrics['city_metrics']:
                    print(f"\n验证 - 各城市:")
                    for city, metrics in sorted(val_metrics['city_metrics'].items()):
                        space_nll_city_str = f"{metrics['space_nll']:7.4f}" if metrics['space_nll'] is not None else "    N/A"
                        time_mae_city_str = f"{metrics['time_mae']:7.4f}" if metrics['time_mae'] is not None else "    N/A"
                        time_mae_days_city_str = f"{metrics['time_mae_days']:7.4f}" if metrics.get('time_mae_days') is not None else "    N/A"
                        time_mae_7d_city_str = f"{metrics['time_mae_window7_norm']:7.4f}" if metrics.get('time_mae_window7_norm') is not None else "    N/A"
                        window_time_mae_city_str = f"{metrics['window_time_mae_days']:7.4f}" if metrics['window_time_mae_days'] is not None else "    N/A"
                        space_ed_city_str = f"{metrics['space_ed']:7.4f}" if metrics['space_ed'] is not None else "    N/A"
                        space_ed_norm_city_str = f"{metrics['space_ed_normalized']:7.4f}" if metrics.get('space_ed_normalized') is not None else "    N/A"
                        print(f"  {city:20s} | "
                              f"Spatial_NLL: {space_nll_city_str}, "
                              f"Time_NLL: {metrics['time_nll']:7.4f}, "
                              f"Spatial_ED: {space_ed_city_str}, "
                              f"Time_MAE: {time_mae_city_str}")
                        print(f"    aux_days: {time_mae_days_city_str}, mae_7d: {time_mae_7d_city_str}, ed_norm: {space_ed_norm_city_str}, window7_days: {window_time_mae_city_str}")
            else:
                print(f"验证 - Loss: {val_metrics['loss']:.4f}")

            print(f"学习率: {current_lr:.6f}")

            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.early_stop_counter = 0
                checkpoint_name = f'best_model_{self.args.city}.pth'
                self._save_checkpoint(
                    checkpoint_name,
                    metric_name='val_loss',
                    metric_value=self.best_val_loss,
                )
                print(f"[OK] Saved best model (val_loss: {self.best_val_loss:.4f})")
            else:
                self.early_stop_counter += 1


            print("-" * 50)

        print("\n训练完成!")
        print(f"最佳验证损失: {self.best_val_loss:.4f}")

    def _move_batch_to_device(self, batch):
        """把一个 batch 放到当前设备。"""
        batch['continuous'] = batch['continuous'].to(self.device, non_blocking=True)
        batch['categorical'] = batch['categorical'].to(self.device, non_blocking=True)
        batch['seq_len'] = batch['seq_len'].to(self.device, non_blocking=True)
        batch['attention_mask'] = batch['attention_mask'].to(self.device, non_blocking=True)
        batch['target']['next_time'] = batch['target']['next_time'].to(self.device, non_blocking=True)
        batch['target']['next_lat'] = batch['target']['next_lat'].to(self.device, non_blocking=True)
        batch['target']['next_lng'] = batch['target']['next_lng'].to(self.device, non_blocking=True)
        batch['target']['next_duration'] = batch['target']['next_duration'].to(self.device, non_blocking=True)
        if 'time_features' in batch:
            batch['time_features'] = batch['time_features'].to(self.device, non_blocking=True)
        return batch

    @staticmethod
    def _validate_regression_losses(dur_loss, int_loss, prefix=""):
        dur_value = float(dur_loss.detach().cpu())
        int_value = float(int_loss.detach().cpu())
        if dur_value < -1e-8 or int_value < -1e-8:
            raise RuntimeError(
                f"Negative regression loss detected at {prefix}: "
                f"dur_loss={dur_value:.6f}, int_loss={int_value:.6f}. "
                "Current source code should not produce negative values."
            )

    @staticmethod
    def _normalize_locations_from_raw(locations, scalers):
        lat_min = scalers['Start_Lat_min']
        lat_max = scalers['Start_Lat_max']
        lng_min = scalers['Start_Lng_min']
        lng_max = scalers['Start_Lng_max']

        lat_denom = max(lat_max - lat_min, 1e-8)
        lng_denom = max(lng_max - lng_min, 1e-8)

        norm_lat = (locations[:, 0] - lat_min) / lat_denom
        norm_lng = (locations[:, 1] - lng_min) / lng_denom
        return np.stack([norm_lat, norm_lng], axis=1)

    def _log_metrics(self, train_metrics, val_metrics, lr):
        """写入 TensorBoard 指标。"""
        if self.writer is None:
            return

        step = self.current_epoch

        for key, value in train_metrics.items():
            self.writer.add_scalar(f'train/{key}', value, step)

        for key, value in val_metrics.items():
            if key != 'city_metrics' and value is not None:
                self.writer.add_scalar(f'val/{key}', value, step)

        self.writer.add_scalar('train/lr', lr, step)

    def _save_checkpoint(self, filename, metric_name=None, metric_value=None):
        """保存当前检查点。"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'saved_metric_name': metric_name,
            'saved_metric_value': metric_value,
            'model_config': getattr(self.args, 'model_config', None),
        }
        save_path = os.path.join(self.args.checkpoint_dir, filename)
        print(f"[DEBUG] Saving to: {save_path}")

        try:
            torch.save(checkpoint, save_path)
            if os.path.exists(save_path):
                size = os.path.getsize(save_path)
                print(f"[DEBUG] Saved successfully! Size: {size / 1024 / 1024:.1f} MB")
            else:
                print(f"[ERROR] Save completed but file not found at {save_path}")
        except Exception as e:
            print(f"[ERROR] Failed to save checkpoint: {e}")
            raise


def parse_args():
    """Parse the paper-aligned New York training configuration."""
    parser = argparse.ArgumentParser(description="Train RCL-STPP on New York")
    project_dir = os.path.dirname(os.path.abspath(__file__))
    default_data_dir = os.path.join(project_dir, "data", "processed")

    parser.add_argument("--data_dir", default=default_data_dir, help="directory containing the processed NY pickle files")
    parser.add_argument("--city", default="NY", choices=["NY"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--early_stop_patience", type=int, default=20)
    parser.add_argument("--checkpoint_dir", default=os.path.join(project_dir, "run", "checkpoints"))
    parser.add_argument("--log_dir", default=os.path.join(project_dir, "run", "logs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)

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


if __name__ == '__main__':
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

    args = parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    print("=" * 50)
    print("RCL-STPP training")
    print("=" * 50)
    print(f"[SOURCE] train.py: {os.path.abspath(__file__)}")
    print(f"[SOURCE] rcl_stpp.py: {rcl_stpp_module.__file__}")

    print("\n加载预处理数据...")
    from data.dataset import load_scalers
    scalers = load_scalers(args.data_dir, city=args.city)
    print(f"归一化参数已加载: {list(scalers.keys())}")
    if scalers.get('time_label_mode') == 'global_relative_time_minmax':
        time_delta_scale = max(
            (scalers['Relative_Time_max'] - scalers['Relative_Time_min']) / 7.0,
            1.0,
        )
    else:
        time_delta_scale = 1.0
    print(f"时间间隔训练尺度: {time_delta_scale:.6f}")

    utm_converter = scalers.get('utm_converter', None)
    if utm_converter is not None:
        print(f"创新3 - UTM投影: 启用 ({utm_converter.zone_code})")
    else:
        print("创新3 - UTM投影: 未找到UTM转换器")

    train_data, val_data, test_data = load_preprocessed_data(args.data_dir, city=args.city)

    print("\n创建DataLoader...")
    train_loader, val_loader, test_loader = create_dataloaders(
        train_data, val_data, test_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        utm_converter=utm_converter,
    )

    print("\nCreating RCL-STPP with the TCMH spatial head...")

    spatial_grid_size = args.spatial_grid_size
    spatial_hidden_dim = args.spatial_hidden_dim

    print(f"模型配置:")
    print(f"  Fourier时间编码: {'启用' if args.use_fourier_time else '关闭'} (K=4)")
    print(f"  TCMH空间头: 启用 (grid={spatial_grid_size}x{spatial_grid_size})")
    print(f"    - spatial hidden dim: {spatial_hidden_dim}")
    print(f"    - 区域分类损失权重: 1.0")
    print(f"    - 偏移回归损失权重: 2.0")

    args.model_config = build_model_config(args, time_delta_scale)
    model = RCLSTPP(**args.model_config)

    trainer = Trainer(model, train_loader, val_loader, args, scalers=scalers, utm_converter=utm_converter)

    trainer.train()
