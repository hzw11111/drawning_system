#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时泳姿识别系统 - Keras版本
支持串口、WiFi、蓝牙等多种数据接收方式
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import joblib
import json
import time
import threading
import queue
from collections import deque, Counter
import serial
import socket
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import seaborn as sns
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")


class ESP32DataReceiver:
    """ESP32数据接收器"""

    def __init__(self, connection_type="serial", **kwargs):
        self.connection_type = connection_type
        self.data_queue = queue.Queue()
        self.running = False
        self.receiving_thread = None
        self.connection = None

        try:
            if connection_type == "serial":
                port = kwargs.get("port", "COM3")
                baudrate = kwargs.get("baudrate", 115200)
                self.connection = serial.Serial(port, baudrate, timeout=1)
                print(f"串口连接成功: {port}")

            elif connection_type == "wifi":
                ip = kwargs.get("ip", "192.168.1.100")
                port = kwargs.get("port", 8080)
                self.connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.connection.connect((ip, port))
                print(f"WiFi连接成功: {ip}:{port}")

            elif connection_type == "bluetooth":
                # 蓝牙连接实现（需要额外库支持）
                print("蓝牙连接暂未实现")

            else:
                raise ValueError(f"不支持的连接类型: {connection_type}")

        except Exception as e:
            print(f"连接失败: {e}")
            self.connection = None

    def start_receiving(self):
        """开始接收数据"""
        if self.connection is None:
            print("没有可用的连接")
            return False

        self.running = True
        self.receiving_thread = threading.Thread(target=self._receive_loop)
        self.receiving_thread.daemon = True
        self.receiving_thread.start()
        print("开始接收数据...")
        return True

    def stop_receiving(self):
        """停止接收数据"""
        self.running = False
        if self.receiving_thread:
            self.receiving_thread.join(timeout=1)

        if self.connection:
            if self.connection_type == "serial":
                self.connection.close()
            elif self.connection_type == "wifi":
                self.connection.close()
        print("停止接收数据")

    def _receive_loop(self):
        """数据接收循环"""
        while self.running:
            try:
                if self.connection_type == "serial":
                    line = self.connection.readline().decode("utf-8").strip()
                    if line:
                        data = self._parse_sensor_data(line)
                        if data:
                            self.data_queue.put(data)

                elif self.connection_type == "wifi":
                    data = self.connection.recv(1024).decode("utf-8")
                    if data:
                        sensor_data = self._parse_sensor_data(data)
                        if sensor_data:
                            self.data_queue.put(sensor_data)

            except Exception as e:
                print(f"接收数据错误: {e}")
                time.sleep(0.1)

    def _parse_sensor_data(self, data_string):
        """解析传感器数据"""
        try:
            # 假设数据格式: "gyroX,gyroY,gyroZ,accX,accY,accZ,magX,magY,magZ"
            values = list(map(float, data_string.split(",")))
            if len(values) == 9:
                return {
                    "timestamp": time.time(),
                    "values": values,
                    "gyroX": values[0],
                    "gyroY": values[1],
                    "gyroZ": values[2],
                    "accX": values[3],
                    "accY": values[4],
                    "accZ": values[5],
                    "magX": values[6],
                    "magY": values[7],
                    "magZ": values[8],
                }
        except Exception as e:
            print(f"解析数据错误: {e}")
            return None

    def get_latest_data(self):
        """获取最新数据"""
        data_list = []
        while not self.data_queue.empty():
            try:
                data_list.append(self.data_queue.get_nowait())
            except queue.Empty:
                break
        return data_list


class SwimmingPredictor:
    """泳姿预测器"""

    def __init__(
        self,
        model_path="best_model.h5",
        scaler_path="scaler.pkl",
        sequence_length=606,
        config_path="model_config.json",
    ):
        self.sequence_length = sequence_length
        self.sensor_buffer = deque(maxlen=sequence_length)
        self.is_ready = False

        # 加载配置
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.class_names = self.config["class_names"]

        # 加载模型
        self.model = keras.models.load_model(model_path)
        print(f"模型已加载: {model_path}")

        # 加载标准化器
        self.scaler = joblib.load(scaler_path)
        print(f"标准化器已加载: {scaler_path}")

        # 预测历史
        self.prediction_history = deque(maxlen=100)
        self.confidence_history = deque(maxlen=100)

    def add_sensor_data(self, sensor_values):
        """添加传感器数据"""
        if len(sensor_values) != 9:
            print(f"传感器数据长度错误: {len(sensor_values)}, 应为9")
            return False

        try:
            # 标准化
            scaled_values = self.scaler.transform([sensor_values])[0]
            self.sensor_buffer.append(scaled_values)

            if len(self.sensor_buffer) == self.sequence_length and not self.is_ready:
                self.is_ready = True
                print("系统准备就绪，开始预测...")

            return True
        except Exception as e:
            print(f"添加数据错误: {e}")
            return False

    def predict(self):
        """进行预测"""
        if not self.is_ready:
            return None, 0.0, [0.0] * len(self.class_names)

        try:
            # 准备输入数据
            sequence = np.array(self.sensor_buffer)
            input_data = sequence.reshape(1, self.sequence_length, 9)

            # 预测
            predictions = self.model.predict(input_data, verbose=0)[0]
            predicted_class = np.argmax(predictions)
            confidence = predictions[predicted_class]

            # 记录历史
            self.prediction_history.append(predicted_class)
            self.confidence_history.append(confidence)

            return predicted_class, confidence, predictions.tolist()

        except Exception as e:
            print(f"预测错误: {e}")
            return None, 0.0, [0.0] * len(self.class_names)

    def get_buffer_status(self):
        """获取缓冲区状态"""
        return len(self.sensor_buffer), self.sequence_length

    def get_prediction_statistics(self, window_size=20):
        """获取最近预测的统计信息"""
        if len(self.prediction_history) < window_size:
            return None, None, None

        recent_predictions = list(self.prediction_history)[-window_size:]
        recent_confidences = list(self.confidence_history)[-window_size:]

        # 计算最频繁的预测
        prediction_counts = Counter(recent_predictions)
        most_common = (
            prediction_counts.most_common(1)[0] if prediction_counts else (None, 0)
        )

        # 计算平均置信度
        avg_confidence = np.mean(recent_confidences)

        # 计算稳定性（预测不变化的比例）
        stability = 1.0 - len(set(recent_predictions)) / len(recent_predictions)

        return most_common[0], avg_confidence, stability


class RealTimeDisplay:
    """实时显示界面"""

    def __init__(self, predictor):
        self.predictor = predictor
        self.fig, self.axes = plt.subplots(2, 2, figsize=(15, 10))
        self.fig.suptitle("泳姿识别实时监控", fontsize=16)

        # 预测结果显示
        self.ax_result = self.axes[0, 0]
        self.ax_result.set_title("当前预测结果")
        self.ax_result.set_xlim(0, 10)
        self.ax_result.set_ylim(0, 10)
        self.ax_result.axis("off")

        # 概率条形图
        self.ax_prob = self.axes[0, 1]
        self.ax_prob.set_title("各类别概率")
        self.ax_prob.set_xlabel("泳姿类别")
        self.ax_prob.set_ylabel("概率")
        self.ax_prob.set_ylim(0, 1)

        # 传感器数据图
        self.ax_sensor = self.axes[1, 0]
        self.ax_sensor.set_title("实时传感器数据")
        self.ax_sensor.set_xlabel("时间步")
        self.ax_sensor.set_ylabel("数值")

        # 预测历史图
        self.ax_history = self.axes[1, 1]
        self.ax_history.set_title("预测历史")
        self.ax_history.set_xlabel("时间")
        self.ax_history.set_ylabel("泳姿类别")

        # 初始化显示元素
        self.result_text = self.ax_result.text(
            5, 5, "", ha="center", va="center", fontsize=20, fontweight="bold"
        )
        self.confidence_text = self.ax_result.text(
            5, 3, "", ha="center", va="center", fontsize=16
        )

        # 概率条形图
        self.prob_bars = self.ax_prob.bar(
            range(len(predictor.class_names)), [0] * len(predictor.class_names)
        )
        self.ax_prob.set_xticks(range(len(predictor.class_names)))
        self.ax_prob.set_xticklabels(predictor.class_names, rotation=45, ha="right")

        # 传感器数据线图
        self.sensor_lines = []
        colors = ["r", "g", "b", "c", "m", "y", "w", "orange", "purple"]
        sensor_names = [
            "GyroX",
            "GyroY",
            "GyroZ",
            "AccX",
            "AccY",
            "AccZ",
            "MagX",
            "MagY",
            "MagZ",
        ]
        for i in range(9):
            (line,) = self.ax_sensor.plot(
                [], [], color=colors[i], label=sensor_names[i], alpha=0.7
            )
            self.sensor_lines.append(line)
        self.ax_sensor.legend(loc="upper right")
        self.ax_sensor.set_xlim(0, 100)
        self.ax_sensor.set_ylim(-3, 3)  # 标准化后的数据范围

        # 预测历史线图
        (self.history_line,) = self.ax_history.plot([], [], "b-", linewidth=2)
        self.ax_history.set_ylim(-0.5, len(predictor.class_names) - 0.5)
        self.ax_history.set_xlim(0, 100)

        # 传感器数据缓存
        self.sensor_data_cache = deque(maxlen=100)
        self.prediction_time_cache = deque(maxlen=100)
        self.prediction_class_cache = deque(maxlen=100)

        plt.tight_layout()

    def update(self, frame):
        """更新显示"""
        # 获取缓冲区状态
        current, total = self.predictor.get_buffer_status()

        # 预测
        predicted_class, confidence, probabilities = self.predictor.predict()

        if predicted_class is not None:
            # 更新预测结果显示
            class_name = self.predictor.class_names[predicted_class]
            self.result_text.set_text(f"预测: {class_name}")

            # 根据置信度设置颜色
            if confidence > 0.9:
                color = "green"
            elif confidence > 0.7:
                color = "orange"
            else:
                color = "red"
            self.result_text.set_color(color)

            self.confidence_text.set_text(f"置信度: {confidence:.4f}")

            # 更新概率条形图
            for bar, prob in zip(self.prob_bars, probabilities):
                bar.set_height(prob)

            # 记录预测历史
            self.prediction_time_cache.append(time.time())
            self.prediction_class_cache.append(predicted_class)

            # 更新预测历史图
            if len(self.prediction_class_cache) > 1:
                times = list(range(len(self.prediction_class_cache)))
                self.history_line.set_data(times, list(self.prediction_class_cache))
                self.ax_history.set_xlim(0, max(100, len(times)))
        else:
            self.result_text.set_text(f"缓冲中... ({current}/{total})")
            self.result_text.set_color("gray")
            self.confidence_text.set_text("")

        # 更新传感器数据显示
        if len(self.predictor.sensor_buffer) > 0:
            sensor_data = np.array(list(self.predictor.sensor_buffer)[-100:])
            self.sensor_data_cache.extend(sensor_data)

            if len(self.sensor_data_cache) > 0:
                times = list(range(len(self.sensor_data_cache)))
                data_array = np.array(self.sensor_data_cache)

                for i, line in enumerate(self.sensor_lines):
                    line.set_data(times, data_array[:, i])

                self.ax_sensor.set_xlim(0, max(100, len(times)))

        return (
            [self.result_text, self.confidence_text, self.history_line]
            + self.sensor_lines
            + list(self.prob_bars)
        )


class RealTimeSystem:
    """实时系统主控制器"""

    def __init__(self, predictor, receiver=None):
        self.predictor = predictor
        self.receiver = receiver
        self.display = None
        self.animation = None
        self.running = False

    def start_gui_mode(self):
        """启动GUI模式"""
        self.display = RealTimeDisplay(self.predictor)
        self.animation = FuncAnimation(
            self.display.fig, self.display.update, interval=100, blit=False
        )
        plt.show()

    def start_console_mode(self, update_interval=100):
        """启动控制台模式"""
        self.running = True
        last_update = 0

        print("=== 泳姿识别实时监控系统 ===")
        print("按 Ctrl+C 停止")
        print()

        try:
            while self.running:
                current_time = time.time() * 1000

                # 获取新数据
                if self.receiver:
                    new_data = self.receiver.get_latest_data()
                    for data in new_data:
                        sensor_values = [
                            data["gyroX"],
                            data["gyroY"],
                            data["gyroZ"],
                            data["accX"],
                            data["accY"],
                            data["accZ"],
                            data["magX"],
                            data["magY"],
                            data["magZ"],
                        ]
                        self.predictor.add_sensor_data(sensor_values)

                # 定期更新显示
                if current_time - last_update >= update_interval:
                    self._console_update()
                    last_update = current_time

                time.sleep(0.01)  # 10ms检查间隔

        except KeyboardInterrupt:
            print("\n停止系统...")
            self.running = False

    def _console_update(self):
        """控制台更新显示"""
        current, total = self.predictor.get_buffer_status()

        if current < total:
            print(
                f"\r缓冲进度: {current:3d}/{total} ({current / total * 100:5.1f}%)",
                end="",
                flush=True,
            )
            return

        # 预测
        predicted_class, confidence, probabilities = self.predictor.predict()

        if predicted_class is not None:
            class_name = self.predictor.class_names[predicted_class]

            # 获取统计信息
            stable_class, avg_confidence, stability = (
                self.predictor.get_prediction_statistics()
            )

            print(f"\n{'=' * 60}")
            print(f"当前预测: {class_name}")
            print(f"置信度: {confidence:.4f}")

            if stable_class is not None:
                print(
                    f"稳定预测: {self.predictor.class_names[stable_class]} (平均置信度: {avg_confidence:.4f}, 稳定性: {stability:.2f})"
                )

            print(f"\n各类别概率:")
            for i, (name, prob) in enumerate(
                zip(self.predictor.class_names, probabilities)
            ):
                marker = "★" if i == predicted_class else "  "
                bar = "█" * int(prob * 20)
                print(f"{marker} {name:12s}: {prob:.4f} {bar}")
            print(f"{'=' * 60}")

    def stop(self):
        """停止系统"""
        self.running = False
        if self.receiver:
            self.receiver.stop_receiving()


def main():
    """主函数"""
    print("=== 泳姿识别实时系统 ===")

    # 检查必要文件
    required_files = ["best_model.h5", "scaler.pkl", "model_config.json"]
    for file in required_files:
        if not os.path.exists(file):
            print(f"错误: 缺少文件 {file}")
            print("请先运行训练程序生成模型文件")
            return

    # 创建预测器
    predictor = SwimmingPredictor()

    # 数据接收设置
    print("\n选择数据接收方式:")
    print("1. 串口连接")
    print("2. WiFi连接")
    print("3. 模拟数据（用于测试）")

    choice = input("请选择 (1-3): ").strip()

    receiver = None

    if choice == "1":
        # 串口连接
        port = input("请输入串口名称 (如 COM3): ").strip() or "COM3"
        baudrate = int(input("请输入波特率 (默认115200): ").strip() or "115200")

        receiver = ESP32DataReceiver("serial", port=port, baudrate=baudrate)
        if not receiver.start_receiving():
            print("串口连接失败，使用模拟数据")
            receiver = None

    elif choice == "2":
        # WiFi连接
        ip = input("请输入ESP32 IP地址: ").strip()
        port = int(input("请输入端口号: ").strip())

        receiver = ESP32DataReceiver("wifi", ip=ip, port=port)
        if not receiver.start_receiving():
            print("WiFi连接失败，使用模拟数据")
            receiver = None

    elif choice == "3":
        # 模拟数据
        print("使用模拟数据进行测试")

    else:
        print("无效选择，使用模拟数据进行测试")

    # 创建实时系统
    system = RealTimeSystem(predictor, receiver)

    # 选择显示模式
    print("\n选择显示模式:")
    print("1. GUI模式（推荐）")
    print("2. 控制台模式")

    mode_choice = input("请选择 (1-2): ").strip()

    try:
        if mode_choice == "1":
            system.start_gui_mode()
        else:
            system.start_console_mode()
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        system.stop()
        print("系统已停止")


if __name__ == "__main__":
    main()
