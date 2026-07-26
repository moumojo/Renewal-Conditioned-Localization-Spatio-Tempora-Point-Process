"""Dataset and batching utilities for the New York RCL-STPP example."""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle


class AccidentDataset(Dataset):
    """把预处理后的事故序列整理成模型输入。"""

    def __init__(self, sequences, labels, utm_converter=None):
        self.sequences = sequences
        self.labels = labels
        self.utm_converter = utm_converter

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        label = self.labels[idx]

        seq_len = len(seq['relative_time'])

        next_lat_raw = label.get('next_lat_raw', label['next_lat'])
        next_lng_raw = label.get('next_lng_raw', label['next_lng'])

        if self.utm_converter is not None and 'utm_x_normalized' in seq and 'utm_y_normalized' in seq:
            lat_normalized = torch.from_numpy(seq['utm_x_normalized']).float()
            lng_normalized = torch.from_numpy(seq['utm_y_normalized']).float()
            next_lat_normalized = torch.tensor(label['next_x_normalized'], dtype=torch.float32)
            next_lng_normalized = torch.tensor(label['next_y_normalized'], dtype=torch.float32)
        elif self.utm_converter is not None:
            from data.utm_utils import latlon_to_utm_batch, utm_to_latlon_batch

            lat = torch.from_numpy(seq['lat']).float()
            lng = torch.from_numpy(seq['lng']).float()

            x, y = latlon_to_utm_batch(lat, lng, self.utm_converter)
            next_x, next_y = latlon_to_utm_batch(
                torch.tensor(next_lat_raw),
                torch.tensor(next_lng_raw),
                self.utm_converter
            )

            x_min = self.utm_converter.x_min if hasattr(self.utm_converter, 'x_min') else 0
            x_max = self.utm_converter.x_max if hasattr(self.utm_converter, 'x_max') else 1
            y_min = self.utm_converter.y_min if hasattr(self.utm_converter, 'y_min') else 0
            y_max = self.utm_converter.y_max if hasattr(self.utm_converter, 'y_max') else 1

            lat_normalized = (x - x_min) / (x_max - x_min + 1e-8)
            lng_normalized = (y - y_min) / (y_max - y_min + 1e-8)
            next_lat_normalized = (next_x - x_min) / (x_max - x_min + 1e-8)
            next_lng_normalized = (next_y - y_min) / (y_max - y_min + 1e-8)
        else:
            # 旧的预处理文件可能只保存了原始经纬度。
            if 'lat_normalized' in seq:
                lat_normalized = torch.from_numpy(seq['lat_normalized']).float()
                lng_normalized = torch.from_numpy(seq['lng_normalized']).float()
                next_lat_normalized = label['next_lat']
                next_lng_normalized = label['next_lng']
            elif 'lat' in seq and 'lng' in seq:
                lat = torch.from_numpy(seq['lat']).float()
                lng = torch.from_numpy(seq['lng']).float()
                lat_min, lat_max = 40.5, 40.9
                lng_min, lng_max = -74.3, -73.7
                lat_normalized = (lat - lat_min) / (lat_max - lat_min + 1e-8)
                lng_normalized = (lng - lng_min) / (lng_max - lng_min + 1e-8)
                next_lat_normalized = label['next_lat']
                next_lng_normalized = label['next_lng']
            else:
                raise KeyError(f"数据中缺少经纬度字段，可用字段: {list(seq.keys())}")

        continuous_features = torch.stack([
            torch.from_numpy(seq['relative_time']).float(),
            lat_normalized,  # UTM归一化X或纬度归一化
            lng_normalized,  # UTM归一化Y或经度归一化
            torch.from_numpy(seq['temperature']).float(),
            torch.from_numpy(seq['humidity']).float(),
            torch.from_numpy(seq['pressure']).float(),
            torch.from_numpy(seq['visibility']).float(),
            torch.from_numpy(seq['wind_speed']).float(),
            torch.from_numpy(seq['duration']).float(),
        ], dim=1)  # [seq_len, 9]

        if 'hour' in seq and 'day_of_week' in seq:
            time_features = torch.stack([
                torch.from_numpy(seq['relative_time']).float(),  # Δt
                torch.from_numpy(seq['hour']).float(),  # hour_of_day
                torch.from_numpy(seq['day_of_week']).float(),  # day_of_week
            ], dim=1)  # [seq_len, 3]
        else:
            # 老数据没这两列，补零就行。
            time_features = torch.stack([
                torch.from_numpy(seq['relative_time']).float(),
                torch.zeros_like(torch.from_numpy(seq['relative_time'])),
                torch.zeros_like(torch.from_numpy(seq['relative_time'])),
            ], dim=1)  # [seq_len, 3]

        categorical_features = torch.stack([
            torch.from_numpy(seq['weather_condition']).long(),
        ], dim=1)  # [seq_len, 1]

        if self.utm_converter is not None:
            next_lat_tensor = next_lat_normalized
            next_lng_tensor = next_lng_normalized
        else:
            next_lat_tensor = torch.tensor(next_lat_normalized, dtype=torch.float32)
            next_lng_tensor = torch.tensor(next_lng_normalized, dtype=torch.float32)

        target = {
            'next_time': torch.tensor(label['next_time'], dtype=torch.float32),
            'next_lat': next_lat_tensor,
            'next_lng': next_lng_tensor,
            'next_lat_raw': torch.tensor(next_lat_raw, dtype=torch.float32),
            'next_lng_raw': torch.tensor(next_lng_raw, dtype=torch.float32),
            'next_duration': torch.tensor(label['next_duration'], dtype=torch.float32),
        }

        return {
            'continuous': continuous_features,
            'categorical': categorical_features,
            'seq_len': seq_len,
            'target': target,
            'city': label['city'],
            'time_features': time_features,
        }


def collate_fn(batch):
    """把变长序列补齐到当前 batch 的最大长度。"""
    max_seq_len = max(item['seq_len'] for item in batch)

    batch_size = len(batch)
    continuous_padded = torch.zeros(batch_size, max_seq_len, 9)
    categorical_padded = torch.zeros(batch_size, max_seq_len, 1, dtype=torch.long)
    seq_lens = torch.zeros(batch_size, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_seq_len, dtype=torch.bool)

    has_time_features = 'time_features' in batch[0]
    if has_time_features:
        time_features_padded = torch.zeros(batch_size, max_seq_len, 3)  # [Δt, hour, day_of_week]

    for i, item in enumerate(batch):
        seq_len = item['seq_len']
        continuous_padded[i, :seq_len, :] = item['continuous']
        categorical_padded[i, :seq_len, :] = item['categorical']
        seq_lens[i] = seq_len
        attention_mask[i, :seq_len] = True
        if has_time_features:
            time_features_padded[i, :seq_len, :] = item['time_features']

    targets = {
        'next_time': torch.stack([item['target']['next_time'] for item in batch]),
        'next_lat': torch.stack([item['target']['next_lat'] for item in batch]),  # 归一化坐标
        'next_lng': torch.stack([item['target']['next_lng'] for item in batch]),
        'next_lat_raw': torch.stack([item['target']['next_lat_raw'] for item in batch]),  # 原始坐标
        'next_lng_raw': torch.stack([item['target']['next_lng_raw'] for item in batch]),
        'next_duration': torch.stack([item['target']['next_duration'] for item in batch]),
    }

    cities = [item['city'] for item in batch]

    result = {
        'continuous': continuous_padded,      # [batch_size, max_seq_len, 9]
        'categorical': categorical_padded,    # [batch_size, max_seq_len, 1]
        'seq_len': seq_lens,                  # [batch_size]
        'attention_mask': attention_mask,     # [batch_size, max_seq_len]
        'target': targets,
        'cities': cities,
    }

    if has_time_features:
        result['time_features'] = time_features_padded  # [batch_size, max_seq_len, 3]

    return result


def create_dataloaders(train_data, val_data, test_data, batch_size=16, num_workers=4, utm_converter=None):
    """创建训练、验证和测试 DataLoader。"""
    train_sequences, train_labels = train_data
    val_sequences, val_labels = val_data
    test_sequences, test_labels = test_data

    train_dataset = AccidentDataset(train_sequences, train_labels, utm_converter=utm_converter)
    val_dataset = AccidentDataset(val_sequences, val_labels, utm_converter=utm_converter)
    test_dataset = AccidentDataset(test_sequences, test_labels, utm_converter=utm_converter)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "pin_memory": True,
    }
    if num_workers and num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    print("\nData loaders created:")
    print(f"  train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  validation: {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"  test: {len(test_dataset)} samples, {len(test_loader)} batches")

    return train_loader, val_loader, test_loader


def load_preprocessed_data(data_dir, city="NY"):
    """Load the chronological New York train, validation and test splits."""
    import os
    if city != "NY":
        raise ValueError("This public example supports city='NY' only.")
    train_file, val_file, test_file = "train_NY.pkl", "val_NY.pkl", "test_NY.pkl"
    print("Loading New York data...")

    with open(os.path.join(data_dir, train_file), 'rb') as f:
        train_data = pickle.load(f)
    with open(os.path.join(data_dir, val_file), 'rb') as f:
        val_data = pickle.load(f)
    with open(os.path.join(data_dir, test_file), 'rb') as f:
        test_data = pickle.load(f)

    print("Data loaded:")
    print(f"  train: {len(train_data[0])} samples")
    print(f"  validation: {len(val_data[0])} samples")
    print(f"  test: {len(test_data[0])} samples")

    return train_data, val_data, test_data


def load_scalers(data_dir, city="NY"):
    """Load train-fitted New York normalization and UTM state."""
    import os
    if city != "NY":
        raise ValueError("This public example supports city='NY' only.")
    scaler_file = "scalers_NY.pkl"

    with open(os.path.join(data_dir, scaler_file), 'rb') as f:
        scalers = pickle.load(f)

    utm_file = scaler_file.replace('scalers_', 'utm_converter_')
    utm_converter = None
    if os.path.exists(os.path.join(data_dir, utm_file)):
        try:
            from data.utm_utils import load_utm_converter
            utm_converter = load_utm_converter(os.path.join(data_dir, utm_file))
            print(f"Loaded UTM converter: {utm_converter.zone_code}")
        except Exception as e:
            print(f"Warning: unable to load the UTM converter: {e}")
    else:
        print(f"UTM converter not found: {utm_file}")

    scalers['utm_converter'] = utm_converter

    return scalers


