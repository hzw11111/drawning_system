#!/usr/bin/env python3
"""
Python TCP客户端，用于接收ESP32发送的九轴传感器数据
通过matplotlib实时显示数据
"""

import socket
import json
import threading
import time
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
import numpy as np

# 设置matplotlib使用支持中文的字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

class TCPClient:
    def __init__(self, host='192.168.1.44', port=8080):
        self.host = host
        self.port = port
        self.socket = None
        self.is_connected = False
        self.data_buffer = deque(maxlen=100)  # 保存最近100个数据点
        
        # 数据存储
        self.timestamps = deque(maxlen=100)
        self.accel_x = deque(maxlen=100)
        self.accel_y = deque(maxlen=100)
        self.accel_z = deque(maxlen=100)
        self.gyro_x = deque(maxlen=100)
        self.gyro_y = deque(maxlen=100)
        self.gyro_z = deque(maxlen=100)
        self.mag_x = deque(maxlen=100)
        self.mag_y = deque(maxlen=100)
        self.mag_z = deque(maxlen=100)
        
        # 设置图表
        self.setup_plots()
        
    def setup_plots(self):
        """设置实时图表"""
        plt.style.use('dark_background')
        self.fig, self.axes = plt.subplots(3, 1, figsize=(12, 10))
        self.fig.suptitle('ESP32 Nine-axis Sensor Real-time Data', fontsize=16)
        
        # 加速度计图表
        self.axes[0].set_title('Accelerometer (m/s²)')
        self.axes[0].set_ylabel('Acceleration (m/s²)')
        self.axes[0].grid(True, alpha=0.3)
        self.accel_lines = [
            self.axes[0].plot([], [], 'r-', label='X-axis', linewidth=1.5)[0],
            self.axes[0].plot([], [], 'g-', label='Y-axis', linewidth=1.5)[0],
            self.axes[0].plot([], [], 'b-', label='Z-axis', linewidth=1.5)[0]
        ]
        self.axes[0].legend(loc='upper right')
        
        # 陀螺仪图表
        self.axes[1].set_title('Gyroscope (rad/s)')
        self.axes[1].set_ylabel('Angular Velocity (rad/s)')
        self.axes[1].grid(True, alpha=0.3)
        self.gyro_lines = [
            self.axes[1].plot([], [], 'r-', label='X-axis', linewidth=1.5)[0],
            self.axes[1].plot([], [], 'g-', label='Y-axis', linewidth=1.5)[0],
            self.axes[1].plot([], [], 'b-', label='Z-axis', linewidth=1.5)[0]
        ]
        self.axes[1].legend(loc='upper right')
        
        # 磁力计图表
        self.axes[2].set_title('Magnetometer (μT)')
        self.axes[2].set_ylabel('Magnetic Field (μT)')
        self.axes[2].set_xlabel('Time (seconds)')
        self.axes[2].grid(True, alpha=0.3)
        self.mag_lines = [
            self.axes[2].plot([], [], 'r-', label='X-axis', linewidth=1.5)[0],
            self.axes[2].plot([], [], 'g-', label='Y-axis', linewidth=1.5)[0],
            self.axes[2].plot([], [], 'b-', label='Z-axis', linewidth=1.5)[0]
        ]
        self.axes[2].legend(loc='upper right')
        
        plt.tight_layout()
        
    def connect(self):
        """连接到ESP32服务器"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(5)  # 5秒超时
            self.socket.connect((self.host, self.port))
            self.is_connected = True
            print(f"成功连接到ESP32: {self.host}:{self.port}")
            
            # 发送连接确认
            self.socket.send(b"CONNECTED\n")
            return True
        except Exception as e:
            print(f"连接失败: {e}")
            self.is_connected = False
            return False
            
    def disconnect(self):
        """断开连接"""
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
        self.is_connected = False
        print("已断开连接")
        
    def receive_data(self):
        """接收数据的线程函数"""
        buffer = ""
        while self.is_connected:
            try:
                data = self.socket.recv(1024)
                if data:
                    # 将接收到的数据添加到缓冲区
                    buffer += data.decode('utf-8', errors='ignore')
                    
                    # 检查是否有完整的JSON行
                    while '\n' in buffer:
                        line, buffer = buffer.split('\n', 1)
                        line = line.strip()
                        if line:
                            try:
                                # 解析JSON数据
                                sensor_data = json.loads(line)
                                self.process_sensor_data(sensor_data)
                            except json.JSONDecodeError as e:
                                print(f"JSON解析错误: {e}")
                                print(f"原始数据: {line}")
                            except Exception as e:
                                print(f"数据处理错误: {e}")
                else:
                    print("连接已断开")
                    self.is_connected = False
                    break
            except socket.timeout:
                continue
            except Exception as e:
                print(f"接收数据错误: {e}")
                self.is_connected = False
                break
                
    def process_sensor_data(self, data):
        """处理传感器数据"""
        try:
            timestamp = data.get('timestamp', 0)
            accel = data.get('acceleration', {})
            gyro = data.get('gyro', {})
            magnetic = data.get('magnetic', {})
            temperature = data.get('temperature', 0)
            is_still = data.get('is_still', False)
            
            # 添加到缓冲区 - 使用数值时间戳而不是字符串
            current_time = time.time()
            self.timestamps.append(current_time)
            
            self.accel_x.append(accel.get('x', 0))
            self.accel_y.append(accel.get('y', 0))
            self.accel_z.append(accel.get('z', 0))
            
            self.gyro_x.append(gyro.get('x', 0))
            self.gyro_y.append(gyro.get('y', 0))
            self.gyro_z.append(gyro.get('z', 0))
            
            self.mag_x.append(magnetic.get('x', 0))
            self.mag_y.append(magnetic.get('y', 0))
            self.mag_z.append(magnetic.get('z', 0))
            
            # 打印数据
            print(f"Time: {current_time}")
            print(f"Accelerometer: X={accel.get('x', 0):.3f}, Y={accel.get('y', 0):.3f}, Z={accel.get('z', 0):.3f}")
            print(f"Gyroscope: X={gyro.get('x', 0):.3f}, Y={gyro.get('y', 0):.3f}, Z={gyro.get('z', 0):.3f}")
            print(f"Magnetometer: X={magnetic.get('x', 0):.1f}, Y={magnetic.get('y', 0):.1f}, Z={magnetic.get('z', 0):.1f}")
            print(f"Temperature: {temperature:.1f}°C, Still: {'Yes' if is_still else 'No'}")
            print("-" * 50)
            
        except Exception as e:
            print(f"处理传感器数据错误: {e}")
            
    def update_plot(self, frame):
        """更新图表"""
        if len(self.timestamps) > 0:
            # 转换时间戳为相对时间（秒）
            if len(self.timestamps) > 0:
                time_base = self.timestamps[0]
                relative_times = [(t - time_base) for t in self.timestamps]
            else:
                relative_times = []
                
            # 更新加速度计图表
            for i, line in enumerate(self.accel_lines):
                if i == 0:  # X轴
                    line.set_data(relative_times, list(self.accel_x))
                elif i == 1:  # Y轴
                    line.set_data(relative_times, list(self.accel_y))
                elif i == 2:  # Z轴
                    line.set_data(relative_times, list(self.accel_z))
            
            # 更新陀螺仪图表
            for i, line in enumerate(self.gyro_lines):
                if i == 0:  # X轴
                    line.set_data(relative_times, list(self.gyro_x))
                elif i == 1:  # Y轴
                    line.set_data(relative_times, list(self.gyro_y))
                elif i == 2:  # Z轴
                    line.set_data(relative_times, list(self.gyro_z))
            
            # 更新磁力计图表
            for i, line in enumerate(self.mag_lines):
                if i == 0:  # X轴
                    line.set_data(relative_times, list(self.mag_x))
                elif i == 1:  # Y轴
                    line.set_data(relative_times, list(self.mag_y))
                elif i == 2:  # Z轴
                    line.set_data(relative_times, list(self.mag_z))
            
            # 调整坐标轴范围
            for ax in self.axes:
                ax.relim()
                ax.autoscale_view()
                
        return self.accel_lines + self.gyro_lines + self.mag_lines
        
    def run(self):
        """运行客户端"""
        if not self.connect():
            print("无法连接到ESP32")
            return
            
        try:
            # 启动数据接收线程
            receive_thread = threading.Thread(target=self.receive_data, daemon=True)
            receive_thread.start()
            
            # 设置动画
            ani = animation.FuncAnimation(
                self.fig, self.update_plot, interval=50, blit=True, cache_frame_data=False
            )
            
            print("实时图表已启动，按Ctrl+C退出")
            plt.show()
            
        except KeyboardInterrupt:
            print("\n程序被用户中断")
        finally:
            self.disconnect()

if __name__ == "__main__":
    # 可以通过命令行参数指定IP和端口
    import sys
    host = '192.168.1.44'
    port = 8080
    
    if len(sys.argv) > 1:
        host = sys.argv[1]
    if len(sys.argv) > 2:
        port = int(sys.argv[2])
    
    print(f"尝试连接到ESP32: {host}:{port}")
    client = TCPClient(host, port)
    client.run()