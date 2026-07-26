"""
New York data preprocessing for RCL-STPP.

This version aligns the temporal pipeline with the baseline paper:
1. Compute global relative time from the initial collection timestamp.
2. Generate non-overlapping 7-day sequences.
3. Split sequences in train / test / validation = 7 / 2 / 1.
4. Fit Min-Max scalers on the training split only.
5. Use globally normalized Relative_Time as the time label.
"""

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class AccidentDataPreprocessor:
    """Traffic accident data preprocessor for New York."""

    def __init__(self, data_path, city="New York", window_days=7):
        self.data_path = data_path
        self.city = city
        self.window_days = window_days
        self.scalers = {}
        self.utm_converter = None

        self.required_features = [
            "Start_Time",
            "End_Time",
            "Start_Lat",
            "Start_Lng",
            "Severity",
            "Temperature(F)",
            "Humidity(%)",
            "Pressure(in)",
            "Visibility(mi)",
            "Wind_Speed(mph)",
            "Weather_Condition",
        ]

        self.city_mapping = {"New York": "New York", "NY": "New York"}

    def load_data(self):
        """Load New York data from the shared CSV."""
        print(f"Loading data: {self.data_path}")
        print(f"City: {self.city}")

        df = pd.read_csv(self.data_path)
        print(f"Raw rows: {len(df)}")

        if "City" in df.columns:
            target_city = self.city_mapping.get(self.city, self.city)
            df = df[df["City"] == target_city]
            print(f"Filtered rows for {target_city}: {len(df)}")

        return df

    def parse_time(self, df):
        """Parse timestamp columns."""
        df = df.copy()
        df["Start_Time"] = pd.to_datetime(df["Start_Time"], errors="coerce")
        df["End_Time"] = pd.to_datetime(df["End_Time"], errors="coerce")
        df = df.dropna(subset=["Start_Time", "End_Time"])
        return df

    def calculate_duration(self, df):
        """Compute accident duration in hours."""
        df = df.copy()
        df["Duration"] = (df["End_Time"] - df["Start_Time"]).dt.total_seconds() / 3600.0
        df.loc[df["Duration"] < 0, "Duration"] = 0
        df.loc[df["Duration"] > 24, "Duration"] = 24
        return df

    def extract_time_features(self, df):
        """Create global relative time and calendar features."""
        df = df.copy()
        min_time = df["Start_Time"].min()
        df["Relative_Time"] = (df["Start_Time"] - min_time).dt.total_seconds() / 86400.0
        df["Log_Relative_Time"] = np.log(df["Relative_Time"] + 1e-6)
        df["Hour"] = df["Start_Time"].dt.hour
        df["DayOfWeek"] = df["Start_Time"].dt.dayofweek
        df["Month"] = df["Start_Time"].dt.month
        return df

    def encode_weather(self, df):
        """Integer-encode weather condition."""
        df = df.copy()
        df["Weather_Condition"] = df["Weather_Condition"].fillna("Clear")
        weather_conditions = sorted(df["Weather_Condition"].unique())
        self.weather_condition_map = {cond: idx for idx, cond in enumerate(weather_conditions)}
        df["Weather_Condition_Encoded"] = df["Weather_Condition"].map(self.weather_condition_map).astype(int)
        return df

    def handle_missing_values(self, df):
        """Fill or remove missing values before sequence generation."""
        df = df.sort_values("Start_Time").reset_index(drop=True)
        before_count = len(df)

        required_fields = ["Start_Lat", "Start_Lng", "Weather_Condition"]
        df = df.dropna(subset=required_fields)

        continuous_features = [
            "Temperature(F)",
            "Humidity(%)",
            "Pressure(in)",
            "Visibility(mi)",
            "Wind_Speed(mph)",
        ]

        for feat in continuous_features:
            df[feat] = df[feat].ffill().bfill().interpolate()

        df = df.dropna(subset=continuous_features)
        after_count = len(df)

        if before_count > after_count:
            print(f"Removed {before_count - after_count} rows after missing-value cleanup")
        else:
            print(f"Missing values handled without row drops. Remaining rows: {after_count}")

        return df

    def create_sequences(self, df):
        """
        Generate paper-style next-event samples inside each non-overlapping
        7-day window.

        For a window containing events [e1, e2, ..., eN], we expand it into:
            [e1] -> e2
            [e1, e2] -> e3
            ...
            [e1, ..., eN-1] -> eN

        So windows remain non-overlapping in time, but each window contributes
        multiple prefix-to-next-event training samples instead of only one
        "window -> first future event" sample.
        """
        sequences = []
        seq_labels = []

        print(f"\nCreating prefix-to-next-event samples for {self.city}...")
        min_time = df["Relative_Time"].min()
        max_time = df["Relative_Time"].max()

        window_count = 0
        current_time = min_time
        while current_time + self.window_days <= max_time:
            window_mask = (df["Relative_Time"] >= current_time) & (
                df["Relative_Time"] < current_time + self.window_days
            )
            window_data = df[window_mask].copy()

            if len(window_data) >= 2:
                window_count += 1
                window_data = window_data.sort_values(["Relative_Time", "Start_Time"]).reset_index(drop=True)

                # 一个窗口拆成多个逐步预测样本。
                for target_idx in range(1, len(window_data)):
                    start_idx = max(0, target_idx - 128)
                    history_data = window_data.iloc[start_idx:target_idx].copy()
                    target_row = window_data.iloc[target_idx]

                    sequences.append(self._extract_sequence_features(history_data))
                    seq_labels.append(self._extract_label(target_row))

            current_time += self.window_days

        print(f"Processed non-overlapping windows: {window_count}")
        print(f"Generated prefix-to-next-event samples: {len(sequences)}")
        return sequences, seq_labels

    def _extract_sequence_features(self, window_data):
        """Build one raw sequence before train-only normalization."""
        return {
            "relative_time": window_data["Relative_Time"].values.astype(np.float32),
            "log_relative_time": window_data["Log_Relative_Time"].values.astype(np.float32),
            "lat": window_data["Start_Lat"].values.astype(np.float32),
            "lng": window_data["Start_Lng"].values.astype(np.float32),
            "lat_raw": window_data["Start_Lat"].values,
            "lng_raw": window_data["Start_Lng"].values,
            "severity": window_data["Severity"].values,
            "weather_condition": window_data["Weather_Condition_Encoded"].values,
            "duration": window_data["Duration"].values.astype(np.float32),
            "temperature": window_data["Temperature(F)"].values.astype(np.float32),
            "humidity": window_data["Humidity(%)"].values.astype(np.float32),
            "pressure": window_data["Pressure(in)"].values.astype(np.float32),
            "visibility": window_data["Visibility(mi)"].values.astype(np.float32),
            "wind_speed": window_data["Wind_Speed(mph)"].values.astype(np.float32),
            "hour": (window_data["Hour"].values / 24.0).astype(np.float32),
            "day_of_week": (window_data["DayOfWeek"].values / 6.0).astype(np.float32),
        }

    def _extract_label(self, next_accident):
        """Build the raw next-event target."""
        return {
            "next_time": float(next_accident["Relative_Time"]),
            "next_lat": float(next_accident["Start_Lat"]),
            "next_lng": float(next_accident["Start_Lng"]),
            "next_lat_raw": next_accident["Start_Lat"],
            "next_lng_raw": next_accident["Start_Lng"],
            "next_severity": next_accident["Severity"],
            "next_duration": float(next_accident["Duration"]),
            "city": self.city,
        }

    def split_data(self, sequences, labels, train_ratio=0.7, test_ratio=0.2):
        """Split into train / test / validation = 7 / 2 / 1 in time order."""
        sequences = list(sequences)
        labels = list(labels)

        total = len(sequences)
        train_end = int(total * train_ratio)
        test_end = int(total * (train_ratio + test_ratio))

        train_data = (sequences[:train_end], labels[:train_end])
        test_data = (sequences[train_end:test_end], labels[train_end:test_end])
        val_data = (sequences[test_end:], labels[test_end:])

        print("\nDataset split (time-ordered):")
        print(f"  Train: {len(train_data[0])} sequences ({train_ratio * 100:.0f}%)")
        print(f"  Test:  {len(test_data[0])} sequences ({test_ratio * 100:.0f}%)")
        print(f"  Val:   {len(val_data[0])} sequences ({(1 - train_ratio - test_ratio) * 100:.0f}%)")

        return train_data, test_data, val_data

    def _fit_scalers_from_train_split(self, train_data):
        """Fit all Min-Max scalers using only the training split."""
        train_sequences, train_labels = train_data

        feature_values = {
            "Temperature(F)": [],
            "Humidity(%)": [],
            "Pressure(in)": [],
            "Visibility(mi)": [],
            "Wind_Speed(mph)": [],
            "Start_Lat": [],
            "Start_Lng": [],
            "Relative_Time": [],
            "Duration": [],
            "Log_Relative_Time": [],
        }

        for sequence in train_sequences:
            feature_values["Temperature(F)"].append(np.asarray(sequence["temperature"], dtype=np.float64))
            feature_values["Humidity(%)"].append(np.asarray(sequence["humidity"], dtype=np.float64))
            feature_values["Pressure(in)"].append(np.asarray(sequence["pressure"], dtype=np.float64))
            feature_values["Visibility(mi)"].append(np.asarray(sequence["visibility"], dtype=np.float64))
            feature_values["Wind_Speed(mph)"].append(np.asarray(sequence["wind_speed"], dtype=np.float64))
            feature_values["Start_Lat"].append(np.asarray(sequence["lat"], dtype=np.float64))
            feature_values["Start_Lng"].append(np.asarray(sequence["lng"], dtype=np.float64))
            feature_values["Relative_Time"].append(np.asarray(sequence["relative_time"], dtype=np.float64))
            feature_values["Duration"].append(np.asarray(sequence["duration"], dtype=np.float64))
            feature_values["Log_Relative_Time"].append(np.asarray(sequence["log_relative_time"], dtype=np.float64))

        for label in train_labels:
            feature_values["Start_Lat"].append(np.asarray([label["next_lat"]], dtype=np.float64))
            feature_values["Start_Lng"].append(np.asarray([label["next_lng"]], dtype=np.float64))
            feature_values["Relative_Time"].append(np.asarray([label["next_time"]], dtype=np.float64))
            feature_values["Duration"].append(np.asarray([label["next_duration"]], dtype=np.float64))
            feature_values["Log_Relative_Time"].append(
                np.asarray([np.log(max(label["next_time"], 1e-6))], dtype=np.float64)
            )

        for feat, values in feature_values.items():
            merged = np.concatenate(values)
            self.scalers[f"{feat}_min"] = float(np.min(merged))
            self.scalers[f"{feat}_max"] = float(np.max(merged))

    def _minmax_transform(self, values, feat_name):
        """Apply train-fitted Min-Max normalization."""
        min_val = self.scalers[f"{feat_name}_min"]
        max_val = self.scalers[f"{feat_name}_max"]
        denom = max(max_val - min_val, 1e-8)
        values = np.asarray(values, dtype=np.float32)
        return ((values - min_val) / denom).astype(np.float32)

    def _normalize_split(self, split_data):
        """Normalize one split using scalers fitted on the training split."""
        sequences, labels = split_data
        normalized_sequences = []
        normalized_labels = []

        for sequence in sequences:
            normalized_sequence = {
                "relative_time": self._minmax_transform(sequence["relative_time"], "Relative_Time"),
                "log_relative_time": self._minmax_transform(
                    sequence["log_relative_time"], "Log_Relative_Time"
                ),
                "lat": self._minmax_transform(sequence["lat"], "Start_Lat"),
                "lng": self._minmax_transform(sequence["lng"], "Start_Lng"),
                "lat_raw": sequence["lat_raw"],
                "lng_raw": sequence["lng_raw"],
                "severity": sequence["severity"],
                "weather_condition": sequence["weather_condition"],
                "duration": self._minmax_transform(sequence["duration"], "Duration"),
                "temperature": self._minmax_transform(sequence["temperature"], "Temperature(F)"),
                "humidity": self._minmax_transform(sequence["humidity"], "Humidity(%)"),
                "pressure": self._minmax_transform(sequence["pressure"], "Pressure(in)"),
                "visibility": self._minmax_transform(sequence["visibility"], "Visibility(mi)"),
                "wind_speed": self._minmax_transform(sequence["wind_speed"], "Wind_Speed(mph)"),
                "hour": np.asarray(sequence["hour"], dtype=np.float32),
                "day_of_week": np.asarray(sequence["day_of_week"], dtype=np.float32),
            }

            if self.utm_converter is not None:
                from data.utm_utils import latlon_to_utm_batch

                seq_lat = np.asarray(sequence["lat_raw"], dtype=np.float32)
                seq_lng = np.asarray(sequence["lng_raw"], dtype=np.float32)
                utm_x, utm_y = latlon_to_utm_batch(seq_lat, seq_lng, self.utm_converter)

                x_min = self.utm_converter.x_min
                x_max = self.utm_converter.x_max
                y_min = self.utm_converter.y_min
                y_max = self.utm_converter.y_max

                normalized_sequence["utm_x_normalized"] = (
                    (np.asarray(utm_x, dtype=np.float32) - x_min) / max(x_max - x_min, 1e-8)
                ).astype(np.float32)
                normalized_sequence["utm_y_normalized"] = (
                    (np.asarray(utm_y, dtype=np.float32) - y_min) / max(y_max - y_min, 1e-8)
                ).astype(np.float32)

            normalized_sequences.append(normalized_sequence)

        for label in labels:
            normalized_label = {
                "next_time": float(self._minmax_transform([label["next_time"]], "Relative_Time")[0]),
                "next_lat": float(self._minmax_transform([label["next_lat"]], "Start_Lat")[0]),
                "next_lng": float(self._minmax_transform([label["next_lng"]], "Start_Lng")[0]),
                "next_lat_raw": label["next_lat_raw"],
                "next_lng_raw": label["next_lng_raw"],
                "next_severity": label["next_severity"],
                "next_duration": float(self._minmax_transform([label["next_duration"]], "Duration")[0]),
                "city": label["city"],
            }

            if self.utm_converter is not None:
                from data.utm_utils import latlon_to_utm_batch

                next_x, next_y = latlon_to_utm_batch(
                    np.asarray([label["next_lat_raw"]], dtype=np.float32),
                    np.asarray([label["next_lng_raw"]], dtype=np.float32),
                    self.utm_converter,
                )
                x_min = self.utm_converter.x_min
                x_max = self.utm_converter.x_max
                y_min = self.utm_converter.y_min
                y_max = self.utm_converter.y_max
                normalized_label["next_x_normalized"] = float(
                    (float(np.asarray(next_x, dtype=np.float32)[0]) - x_min) / max(x_max - x_min, 1e-8)
                )
                normalized_label["next_y_normalized"] = float(
                    (float(np.asarray(next_y, dtype=np.float32)[0]) - y_min) / max(y_max - y_min, 1e-8)
                )

            normalized_labels.append(normalized_label)

        return normalized_sequences, normalized_labels

    def save_data(self, train_data, test_data, val_data, output_dir):
        """Save processed datasets and scalers."""
        os.makedirs(output_dir, exist_ok=True)

        with open(f"{output_dir}/train_NY.pkl", "wb") as f:
            pickle.dump(train_data, f)
        with open(f"{output_dir}/test_NY.pkl", "wb") as f:
            pickle.dump(test_data, f)
        with open(f"{output_dir}/val_NY.pkl", "wb") as f:
            pickle.dump(val_data, f)

        self.scalers["time_label_mode"] = "global_relative_time_minmax"
        self.scalers["sequence_time_mode"] = "global_relative_time_minmax"
        self.scalers["time_metric_unit"] = "days"

        with open(f"{output_dir}/scalers_NY.pkl", "wb") as f:
            pickle.dump(self.scalers, f)

        self._create_and_save_utm_converter(output_dir)

        print(f"\nSaved processed data to: {output_dir}")
        print("  - train_NY.pkl")
        print("  - test_NY.pkl")
        print("  - val_NY.pkl")
        print("  - scalers_NY.pkl")
        print("  - utm_converter_NY.pkl")

    def _create_and_save_utm_converter(self, output_dir):
        """Create (if needed) and save the UTM converter from train-fit lat/lng ranges."""
        try:
            from data.utm_utils import UTMConverter, save_utm_converter

            if self.utm_converter is None:
                lng_min = self.scalers["Start_Lng_min"]
                lng_max = self.scalers["Start_Lng_max"]
                lat_min = self.scalers["Start_Lat_min"]
                lat_max = self.scalers["Start_Lat_max"]
                self.utm_converter = UTMConverter(lng_min, lng_max, lat_min, lat_max)

            converter = self.utm_converter
            save_utm_converter(converter, f"{output_dir}/utm_converter_NY.pkl")

            print("\nInnovation 3 - UTM converter created:")
            print(f"  UTM zone: {converter.utm_zone}{converter.hemisphere[0].upper()}")
            print(f"  EPSG code: {converter.zone_code}")
            print(f"  X range: [{converter.x_min:.1f}, {converter.x_max:.1f}] m")
            print(f"  Y range: [{converter.y_min:.1f}, {converter.y_max:.1f}] m")
        except ImportError:
            print("\nWarning: pyproj is not installed, skipping UTM converter generation")
            print("  Install with: pip install pyproj")

    def prepare_utm_converter(self):
        """Create a reusable UTM converter before split normalization."""
        try:
            from data.utm_utils import UTMConverter

            lng_min = self.scalers["Start_Lng_min"]
            lng_max = self.scalers["Start_Lng_max"]
            lat_min = self.scalers["Start_Lat_min"]
            lat_max = self.scalers["Start_Lat_max"]
            self.utm_converter = UTMConverter(lng_min, lng_max, lat_min, lat_max)
            print("\nPrecomputed UTM converter for offline coordinate projection.")
        except ImportError:
            self.utm_converter = None
            print("\nWarning: pyproj is not installed, processed data will not contain offline UTM coordinates.")

    def print_normalization_info(self):
        """Print fitted scaler ranges."""
        print(f"\n{self.city} normalization ranges (fit on training split):")
        print(f"  Start_Lat: [{self.scalers.get('Start_Lat_min', 'N/A')}, {self.scalers.get('Start_Lat_max', 'N/A')}]")
        print(f"  Start_Lng: [{self.scalers.get('Start_Lng_min', 'N/A')}, {self.scalers.get('Start_Lng_max', 'N/A')}]")
        print(
            f"  Relative_Time: [{self.scalers.get('Relative_Time_min', 'N/A')}, "
            f"{self.scalers.get('Relative_Time_max', 'N/A')}]"
        )
        lat_span = self.scalers.get("Start_Lat_max", 0) - self.scalers.get("Start_Lat_min", 0)
        lng_span = self.scalers.get("Start_Lng_max", 0) - self.scalers.get("Start_Lng_min", 0)
        print(f"  Latitude span: {lat_span:.4f}")
        print(f"  Longitude span: {lng_span:.4f}")


def main():
    """Run preprocessing for New York."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    parser = argparse.ArgumentParser(description="Preprocess the New York subset of US-Accidents")
    parser.add_argument(
        "--input_csv",
        default=os.path.join(project_dir, "data", "raw", "US_Accidents_March23.csv"),
        help="US-Accidents CSV containing a City column",
    )
    parser.add_argument(
        "--output_dir",
        default=os.path.join(project_dir, "data", "processed"),
        help="output directory for the chronological NY splits and train-fitted scalers",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("New York preprocessing - paper-aligned setup")
    print("=" * 60)

    preprocessor = AccidentDataPreprocessor(data_path=args.input_csv, city="New York", window_days=7)

    df = preprocessor.load_data()
    df = preprocessor.parse_time(df)
    df = preprocessor.calculate_duration(df)
    df = preprocessor.extract_time_features(df)
    df = preprocessor.handle_missing_values(df)
    df = preprocessor.encode_weather(df)

    sequences, labels = preprocessor.create_sequences(df)
    train_raw, test_raw, val_raw = preprocessor.split_data(sequences, labels)

    preprocessor._fit_scalers_from_train_split(train_raw)
    preprocessor.prepare_utm_converter()
    preprocessor.print_normalization_info()

    train_data = preprocessor._normalize_split(train_raw)
    test_data = preprocessor._normalize_split(test_raw)
    val_data = preprocessor._normalize_split(val_raw)

    preprocessor.save_data(train_data, test_data, val_data, args.output_dir)

    print("\n" + "=" * 60)
    print("Preprocessing complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
