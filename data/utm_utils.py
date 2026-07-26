"""
UTM投影工具 - 将经纬度转换为米制平面坐标

创新3：UTM坐标 + 各向异性扩散

为什么需要UTM：
- 经纬度是球面坐标，不同位置的1度代表不同距离
- UTM投影将坐标转换为米制，适合各向异性扩散
- 纬度1度 ≈ 111km，经度1度 ≈ 111×cos(纬度)km（随纬度变化）
"""

import numpy as np
from pyproj import Transformer
import torch
import pickle


class UTMConverter:
    """UTM坐标转换器"""

    def __init__(self, lon_min, lon_max, lat_min, lat_max):
        """
        根据数据范围自动选择UTM分区

        Args:
            lon_min, lon_max: 经度范围
            lat_min, lat_max: 纬度范围
        """
        lon_center = (lon_min + lon_max) / 2
        lat_center = (lat_min + lat_max) / 2

        utm_zone = int((lon_center + 180) / 6) + 1

        hemisphere = 'north' if lat_center >= 0 else 'south'

        zone_code = self._get_epsg_code(utm_zone, hemisphere)
        self.transformer = Transformer.from_crs("EPSG:4326", zone_code, always_xy=True)

        self.lon_min = lon_min
        self.lon_max = lon_max
        self.lat_min = lat_min
        self.lat_max = lat_max
        self.utm_zone = utm_zone
        self.hemisphere = hemisphere
        self.zone_code = zone_code

        # 四个角点够用来定归一化范围。
        x1, y1 = self.latlon_to_utm(lat_min, lon_min)
        x2, y2 = self.latlon_to_utm(lat_min, lon_max)
        x3, y3 = self.latlon_to_utm(lat_max, lon_min)
        x4, y4 = self.latlon_to_utm(lat_max, lon_max)
        self.x_min = min(x1, x2, x3, x4)
        self.x_max = max(x1, x2, x3, x4)
        self.y_min = min(y1, y2, y3, y4)
        self.y_max = max(y1, y2, y3, y4)

    def _get_epsg_code(self, zone, hemisphere):
        """根据分区号和半球获取EPSG代码"""
        if hemisphere == 'north':
            return f"EPSG:326{zone:02d}"
        else:
            return f"EPSG:327{zone:02d}"

    def latlon_to_utm(self, lat, lon):
        """经纬度转UTM"""
        x, y = self.transformer.transform(lon, lat)
        return x, y

    def utm_to_latlon(self, x, y):
        """UTM转经纬度"""
        lon, lat = self.transformer.transform(x, y, direction='INVERSE')
        return lat, lon

    def to_dict(self):
        """转为字典保存"""
        return {
            'lon_min': self.lon_min,
            'lon_max': self.lon_max,
            'lat_min': self.lat_min,
            'lat_max': self.lat_max,
            'utm_zone': self.utm_zone,
            'hemisphere': self.hemisphere,
            'zone_code': self.zone_code,
            'x_min': self.x_min,
            'x_max': self.x_max,
            'y_min': self.y_min,
            'y_max': self.y_max,
        }

    @classmethod
    def from_dict(cls, dict_data):
        """从字典恢复"""
        converter = cls.__new__(cls)
        converter.lon_min = dict_data['lon_min']
        converter.lon_max = dict_data['lon_max']
        converter.lat_min = dict_data['lat_min']
        converter.lat_max = dict_data['lat_max']
        converter.utm_zone = dict_data['utm_zone']
        converter.hemisphere = dict_data['hemisphere']
        converter.zone_code = dict_data['zone_code']
        converter.transformer = Transformer.from_crs("EPSG:4326", dict_data['zone_code'], always_xy=True)
        if 'x_min' in dict_data:
            converter.x_min = dict_data['x_min']
            converter.x_max = dict_data['x_max']
            converter.y_min = dict_data['y_min']
            converter.y_max = dict_data['y_max']
        else:
            # 老文件没存边界，现场补回来。
            x1, y1 = converter.latlon_to_utm(converter.lat_min, converter.lon_min)
            x2, y2 = converter.latlon_to_utm(converter.lat_min, converter.lon_max)
            x3, y3 = converter.latlon_to_utm(converter.lat_max, converter.lon_min)
            x4, y4 = converter.latlon_to_utm(converter.lat_max, converter.lon_max)
            converter.x_min = min(x1, x2, x3, x4)
            converter.x_max = max(x1, x2, x3, x4)
            converter.y_min = min(y1, y2, y3, y4)
            converter.y_max = max(y1, y2, y3, y4)
        return converter


def latlon_to_utm_batch(lat_tensor, lng_tensor, converter):
    """
    批量投影经纬度到UTM

    Args:
        lat_tensor: 纬度张量 [N] 或 [N, 1]
        lng_tensor: 经度张量 [N] 或 [N, 1]
        converter: UTMConverter对象

    Returns:
        x_tensor, y_tensor: UTM坐标张量 [N]
    """
    device = lat_tensor.device if isinstance(lat_tensor, torch.Tensor) else None

    lat_np = lat_tensor.cpu().numpy() if isinstance(lat_tensor, torch.Tensor) else lat_tensor
    lng_np = lng_tensor.cpu().numpy() if isinstance(lng_tensor, torch.Tensor) else lng_tensor

    lat_flat = lat_np.flatten()
    lng_flat = lng_np.flatten()

    x_list, y_list = [], []
    for lat, lon in zip(lat_flat, lng_flat):
        x, y = converter.latlon_to_utm(lat, lon)
        x_list.append(x)
        y_list.append(y)

    x_np = np.array(x_list, dtype=np.float32).reshape(lat_np.shape)
    y_np = np.array(y_list, dtype=np.float32).reshape(lat_np.shape)

    if device is not None:
        x_tensor = torch.from_numpy(x_np).to(device).float()
        y_tensor = torch.from_numpy(y_np).to(device).float()
    else:
        x_tensor = x_np
        y_tensor = y_np

    return x_tensor, y_tensor


def utm_to_latlon_batch(x_tensor, y_tensor, converter):
    """批量从UTM投影回经纬度"""
    device = x_tensor.device if isinstance(x_tensor, torch.Tensor) else None

    x_np = x_tensor.cpu().numpy() if isinstance(x_tensor, torch.Tensor) else x_tensor
    y_np = y_tensor.cpu().numpy() if isinstance(y_tensor, torch.Tensor) else y_tensor

    x_flat = x_np.flatten()
    y_flat = y_np.flatten()

    lat_list, lon_list = [], []
    for x, y in zip(x_flat, y_flat):
        lat, lon = converter.utm_to_latlon(x, y)
        lat_list.append(lat)
        lon_list.append(lon)

    lat_np = np.array(lat_list, dtype=np.float32).reshape(x_np.shape)
    lon_np = np.array(lon_list, dtype=np.float32).reshape(x_np.shape)

    if device is not None:
        lat_tensor = torch.from_numpy(lat_np).to(device).float()
        lon_tensor = torch.from_numpy(lon_np).to(device).float()
    else:
        lat_tensor = lat_np
        lon_tensor = lon_np

    return lat_tensor, lon_tensor


def save_utm_converter(converter, filepath):
    """保存UTM转换器"""
    with open(filepath, 'wb') as f:
        pickle.dump(converter.to_dict(), f)


def load_utm_converter(filepath):
    """加载UTM转换器"""
    with open(filepath, 'rb') as f:
        dict_data = pickle.load(f)
    return UTMConverter.from_dict(dict_data)


if __name__ == '__main__':
    print("测试UTM投影...")

    lat_min, lat_max = 33.9, 34.2
    lng_min, lng_max = -118.5, -118.1

    converter = UTMConverter(lng_min, lng_max, lat_min, lat_max)
    print(f"UTM分区: {converter.utm_zone}{converter.hemisphere[0].upper()}")
    print(f"EPSG: {converter.zone_code}")

    lat, lon = 34.0, -118.3
    x, y = converter.latlon_to_utm(lat, lon)
    print(f"({lat}, {lon}) -> ({x:.1f}m, {y:.1f}m)")

    lat_b, lon_b = converter.utm_to_latlon(x, y)
    print(f"({x:.1f}m, {y:.1f}m) -> ({lat_b:.6f}, {lon_b:.6f})")

    print("\n测试通过!")
