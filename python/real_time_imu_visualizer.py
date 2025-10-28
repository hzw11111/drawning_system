#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ESP32九轴IMU数据实时可视化程序
连接ESP32的TCP服务器，接收九轴传感器数据并实时显示在折线图上
"""

import socket
import json
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque
import numpy as np
from datetime import datetime
import tensorflow as tf
from tensorflow import keras
import joblib
import os
import sys


class IMUVisualizer:
    """九轴IMU数据实时可视化器"""
    
    def __init__(self, esp32_ip, port=8080, max_points=200, model_path=None, scaler_path=None):
        self.esp32_ip = esp32_ip
        self.port = port
        self.max_points = max_points
        
        # 数据缓冲区
        self.time_data = deque(maxlen=max_points)
        self.accel_x = deque(maxlen=max_points)
        self.accel_y = deque(maxlen=max_points)
        self.accel_z = deque(maxlen=max_points)
        self.gyro_x = deque(maxlen=max_points)
        self.gyro_y = deque(maxlen=max_points)
        self.gyro_z = deque(maxlen=max_points)
        self.mag_x = deque(maxlen=max_points)
        self.mag_y = deque(maxlen=max_points)
        self.mag_z = deque(maxlen=max_points)
        self.temp = deque(maxlen=max_points)
        
        self.socket = None
        self.connected = False
        self.start_time = None
        
        # 加载模型和标准化器
        self.model = None
        self.scaler = None
        self.class_names = [
            "蛙泳", "蝶泳", "仰泳左侧", "仰泳右侧", 
            "自由泳左侧", "自由泳右侧", "滚翻", "转身", 
            "蹬壁", "边上技术动作"
        ]
        self.sequence_length = 606
        
        # 自动查找模型文件路径
        if model_path is None:
            # 尝试多个可能的路径
            possible_paths = [
                "bin/best_model.keras",           # 从工作区根目录运行
                "../bin/best_model.keras",        # 从python目录运行
                "../../bin/best_model.keras",     # 从更深的目录运行
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
        
        if scaler_path is None:
            possible_paths = [
                "bin/scaler.pkl",
                "../bin/scaler.pkl",
                "../../bin/scaler.pkl",
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    scaler_path = path
                    break
        
        if model_path and scaler_path and os.path.exists(model_path) and os.path.exists(scaler_path):
            try:
                self.model = keras.models.load_model(model_path)
                self.scaler = joblib.load(scaler_path)
                print(f"✓ 模型已加载: {model_path}")
                print(f"✓ 标准化器已加载: {scaler_path}")
            except Exception as e:
                print(f"✗ 加载模型失败: {e}")
                print("将继续运行但不进行预测")
        else:
            print("✗ 未找到模型文件，将继续运行但不进行预测")
            print("提示：请确保以下文件存在：")
            print("  - bin/best_model.keras")
            print("  - bin/scaler.pkl")
        
        # 预测相关的缓冲区
        self.prediction_buffer = deque(maxlen=self.sequence_length)
        self.current_prediction = "等待数据..."
        self.current_confidence = 0.0
        self.prediction_counter = 0  # 用于控制预测频率
        self.is_drowning = False  # 溺水状态标志
        self.drowning_threshold = 0.6  # 溺水检测阈值
        self.drowning_alert_count = 0  # 连续溺水警报计数
        self.last_drowning_state = False  # 上一次的溺水状态

    def connect(self):
        """连接到ESP32的TCP服务器"""
        try:
            print(f"正在连接到 {self.esp32_ip}:{self.port}...")
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(5)
            self.socket.connect((self.esp32_ip, self.port))
            self.socket.settimeout(1)
            self.connected = True
            self.start_time = datetime.now()
            print("连接成功！")
            return True
        except Exception as e:
            print(f"连接失败: {e}")
            self.connected = False
            return False
    
    def disconnect(self):
        """断开TCP连接"""
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
        self.connected = False
        print("已断开连接")
    
    def receive_data(self):
        """接收并解析ESP32发送的数据"""
        if not self.connected:
            return None
        
        try:
            data = self.socket.recv(4096).decode('utf-8')
            if not data:
                print("连接已断开")
                self.connected = False
                return None
            
            lines = data.strip().split('\n')
            for line in lines:
                if line:
                    try:
                        json_data = json.loads(line)
                        return json_data
                    except json.JSONDecodeError:
                        continue
            
            return None
            
        except socket.timeout:
            return None
        except ConnectionResetError:
            print("连接被重置")
            self.connected = False
            return None
        except Exception as e:
            print(f"接收数据错误: {e}")
            self.connected = False
            return None

    def update_data(self, data):
        """更新数据缓冲区"""
        if data is None:
            return
        
        current_time = (datetime.now() - self.start_time).total_seconds()
        self.time_data.append(current_time)
        
        accel = data.get('acceleration', {})
        self.accel_x.append(accel.get('x', 0))
        self.accel_y.append(accel.get('y', 0))
        self.accel_z.append(accel.get('z', 0))
        
        gyro = data.get('gyro', {})
        self.gyro_x.append(gyro.get('x', 0))
        self.gyro_y.append(gyro.get('y', 0))
        self.gyro_z.append(gyro.get('z', 0))
        
        mag = data.get('magnetic', {})
        self.mag_x.append(mag.get('x', 0))
        self.mag_y.append(mag.get('y', 0))
        self.mag_z.append(mag.get('z', 0))
        
        self.temp.append(data.get('temperature', 0))
        
        # 更新预测缓冲区
        if self.model is not None and self.scaler is not None:
            sensor_values = [
                accel.get('x', 0), accel.get('y', 0), accel.get('z', 0),
                gyro.get('x', 0), gyro.get('y', 0), gyro.get('z', 0),
                mag.get('x', 0), mag.get('y', 0), mag.get('z', 0)
            ]
            
            # 标准化数据
            try:
                scaled_values = self.scaler.transform([sensor_values])[0]
                self.prediction_buffer.append(scaled_values)
                
                # 每10个数据点进行一次预测（降低预测频率，提高性能）
                self.prediction_counter += 1
                if self.prediction_counter >= 10:
                    self.prediction_counter = 0
                    # 只要有足够的数据就进行预测（至少100个点）
                    if len(self.prediction_buffer) >= 100:
                        self.make_prediction()
            except Exception as e:
                print(f"预测错误: {e}")

    def play_alert_sound(self):
        """播放警报声音（跨平台）"""
        try:
            # Windows系统
            if sys.platform == 'win32':
                import winsound
                # 播放系统警报声
                winsound.MessageBeep(winsound.MB_ICONHAND)
            # macOS系统
            elif sys.platform == 'darwin':
                os.system('afplay /System/Library/Sounds/Sosumi.aiff')
            # Linux系统
            else:
                os.system('paplay /usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga 2>/dev/null || beep 2>/dev/null || echo -e "\a"')
        except Exception as e:
            # 如果播放失败，使用终端蜂鸣声
            print('\a')  # ASCII bell character
    
    def make_prediction(self):
        """进行泳姿预测"""
        try:
            # 准备输入数据
            sequence = np.array(self.prediction_buffer)
            current_length = len(sequence)
            
            # 如果数据不足606个，使用零填充
            if current_length < self.sequence_length:
                # 前面填充零（表示没有数据）
                padding = np.zeros((self.sequence_length - current_length, 9))
                sequence = np.vstack([padding, sequence])
            
            input_data = sequence.reshape(1, self.sequence_length, 9)
            
            # 预测
            predictions = self.model.predict(input_data, verbose=0)[0]
            predicted_class = np.argmax(predictions)
            confidence = predictions[predicted_class]
            
            # 溺水检测：当最高置信度低于阈值时判定为异常
            if confidence < self.drowning_threshold:
                self.is_drowning = True
                self.current_prediction = "⚠️ 异常状态 (可能溺水)"
                self.current_confidence = confidence
                
                # 检测到溺水状态
                if not self.last_drowning_state:
                    # 从正常状态转为溺水状态
                    self.drowning_alert_count = 1
                    print("\n" + "="*50)
                    print("⚠️  警告：检测到异常状态！可能溺水！")
                    print(f"   置信度: {confidence:.2%} (低于阈值 {self.drowning_threshold:.0%})")
                    print("="*50 + "\n")
                    self.play_alert_sound()
                else:
                    # 持续溺水状态
                    self.drowning_alert_count += 1
                    if self.drowning_alert_count % 5 == 0:  # 每5次预测提醒一次
                        print(f"⚠️  持续异常状态 (第{self.drowning_alert_count}次)")
                        self.play_alert_sound()
            else:
                self.is_drowning = False
                self.current_prediction = self.class_names[predicted_class]
                self.current_confidence = confidence
                
                # 从溺水状态恢复
                if self.last_drowning_state:
                    print("\n" + "="*50)
                    print("✓ 状态恢复正常")
                    print(f"   识别为: {self.class_names[predicted_class]}")
                    print(f"   置信度: {confidence:.2%}")
                    print("="*50 + "\n")
                    self.drowning_alert_count = 0
            
            self.last_drowning_state = self.is_drowning
        except Exception as e:
            print(f"预测失败: {e}")
    
    def setup_plot(self):
        """设置matplotlib图表"""
        # 设置中文字体
        try:
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
            plt.rcParams['axes.unicode_minus'] = False
        except:
            pass
        
        # 创建5个子图：加速度、陀螺仪、磁力计、温度、预测结果
        self.fig = plt.figure(figsize=(14, 12))
        gs = self.fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 1, 0.5], hspace=0.3)
        
        self.ax_accel = self.fig.add_subplot(gs[0])
        self.ax_gyro = self.fig.add_subplot(gs[1])
        self.ax_mag = self.fig.add_subplot(gs[2])
        self.ax_temp = self.fig.add_subplot(gs[3])
        self.ax_pred = self.fig.add_subplot(gs[4])
        
        self.fig.suptitle('ESP32九轴IMU实时数据与泳姿识别', fontsize=16)
        
        # 加速度子图
        self.line_accel_x, = self.ax_accel.plot([], [], 'r-', label='X', linewidth=1.5)
        self.line_accel_y, = self.ax_accel.plot([], [], 'g-', label='Y', linewidth=1.5)
        self.line_accel_z, = self.ax_accel.plot([], [], 'b-', label='Z', linewidth=1.5)
        self.ax_accel.set_ylabel('加速度 (m/s²)')
        self.ax_accel.legend(loc='upper right')
        self.ax_accel.grid(True, alpha=0.3)
        
        # 陀螺仪子图
        self.line_gyro_x, = self.ax_gyro.plot([], [], 'r-', label='X', linewidth=1.5)
        self.line_gyro_y, = self.ax_gyro.plot([], [], 'g-', label='Y', linewidth=1.5)
        self.line_gyro_z, = self.ax_gyro.plot([], [], 'b-', label='Z', linewidth=1.5)
        self.ax_gyro.set_ylabel('陀螺仪 (rad/s)')
        self.ax_gyro.legend(loc='upper right')
        self.ax_gyro.grid(True, alpha=0.3)
        
        # 磁力计子图
        self.line_mag_x, = self.ax_mag.plot([], [], 'r-', label='X', linewidth=1.5)
        self.line_mag_y, = self.ax_mag.plot([], [], 'g-', label='Y', linewidth=1.5)
        self.line_mag_z, = self.ax_mag.plot([], [], 'b-', label='Z', linewidth=1.5)
        self.ax_mag.set_ylabel('磁力计 (μT)')
        self.ax_mag.legend(loc='upper right')
        self.ax_mag.grid(True, alpha=0.3)
        
        # 温度子图
        self.line_temp, = self.ax_temp.plot([], [], 'orange', label='Temp', linewidth=2)
        self.ax_temp.set_xlabel('时间 (秒)')
        self.ax_temp.set_ylabel('温度 (°C)')
        self.ax_temp.legend(loc='upper right')
        self.ax_temp.grid(True, alpha=0.3)
        
        # 预测结果显示区域
        self.ax_pred.axis('off')
        self.pred_text = self.ax_pred.text(
            0.5, 0.5, '', 
            ha='center', va='center', 
            fontsize=20, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
        )

    def animate(self, frame):
        """动画更新函数"""
        # 检查连接状态
        if not self.connected:
            return
        
        data = self.receive_data()
        if data:
            self.update_data(data)
        
        if len(self.time_data) == 0:
            return
        
        time_array = np.array(self.time_data)
        
        # 更新加速度图
        self.line_accel_x.set_data(time_array, np.array(self.accel_x))
        self.line_accel_y.set_data(time_array, np.array(self.accel_y))
        self.line_accel_z.set_data(time_array, np.array(self.accel_z))
        self.ax_accel.relim()
        self.ax_accel.autoscale_view()
        
        # 更新陀螺仪图
        self.line_gyro_x.set_data(time_array, np.array(self.gyro_x))
        self.line_gyro_y.set_data(time_array, np.array(self.gyro_y))
        self.line_gyro_z.set_data(time_array, np.array(self.gyro_z))
        self.ax_gyro.relim()
        self.ax_gyro.autoscale_view()
        
        # 更新磁力计图
        self.line_mag_x.set_data(time_array, np.array(self.mag_x))
        self.line_mag_y.set_data(time_array, np.array(self.mag_y))
        self.line_mag_z.set_data(time_array, np.array(self.mag_z))
        self.ax_mag.relim()
        self.ax_mag.autoscale_view()
        
        # 更新温度图
        self.line_temp.set_data(time_array, np.array(self.temp))
        self.ax_temp.relim()
        self.ax_temp.autoscale_view()
        
        # 更新预测结果显示
        if self.model is not None:
            buffer_status = f"{len(self.prediction_buffer)}/{self.sequence_length}"
            buffer_percent = len(self.prediction_buffer) / self.sequence_length * 100
            
            if len(self.prediction_buffer) < 100:
                pred_text = f"收集数据中...\n进度: {buffer_percent:.1f}%"
                self.pred_text.set_bbox(dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
            else:
                # 溺水检测显示
                if self.is_drowning:
                    pred_text = f"⚠️ 警告：异常状态！\n可能溺水\n置信度: {self.current_confidence:.2%}\n数据: {buffer_status}"
                    self.pred_text.set_bbox(dict(boxstyle='round', facecolor='red', alpha=0.9, edgecolor='darkred', linewidth=3))
                    self.pred_text.set_color('white')
                    self.pred_text.set_fontsize(22)
                else:
                    pred_text = f"状态: {self.current_prediction}\n置信度: {self.current_confidence:.2%}\n数据: {buffer_status}"
                    self.pred_text.set_color('black')
                    self.pred_text.set_fontsize(20)
                    
                    # 根据置信度改变颜色
                    if self.current_confidence > 0.8:
                        self.pred_text.set_bbox(dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
                    elif self.current_confidence >= 0.6:
                        self.pred_text.set_bbox(dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
                    else:
                        # 这个分支理论上不会到达，因为<0.6已经被判定为溺水
                        self.pred_text.set_bbox(dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
            
            self.pred_text.set_text(pred_text)
        else:
            self.pred_text.set_text("模型未加载")
    
    def run(self):
        """运行可视化程序"""
        if not self.connect():
            return
        
        try:
            self.setup_plot()
            anim = FuncAnimation(self.fig, self.animate, interval=100, blit=False)
            plt.show()
        except KeyboardInterrupt:
            print("\n程序被用户中断")
        except Exception as e:
            print(f"运行错误: {e}")
        finally:
            self.disconnect()



def main():
    """主函数"""
    print("=" * 50)
    print("ESP32九轴IMU数据实时可视化程序")
    print("=" * 50)
    
    esp32_ip = input("请输入ESP32的IP地址（例如：192.168.1.100）: ").strip()
    
    if not esp32_ip:
        print("错误：IP地址不能为空")
        return
    
    visualizer = IMUVisualizer(esp32_ip, port=8080, max_points=200)
    visualizer.run()


if __name__ == "__main__":
    main()
