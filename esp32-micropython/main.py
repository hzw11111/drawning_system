from machine import Pin
import time
import math
import network
import socket
import json
from uart_accelerometer import UARTAccelerometer


class MovingAverageFilter:
    """简单移动平均滤波器"""

    def __init__(self, size=5):
        self.size = size
        self.buffer = []

    def update(self, value):
        self.buffer.append(value)
        if len(self.buffer) > self.size:
            self.buffer.pop(0)
        return sum(self.buffer) / len(self.buffer)


class WiFiManager:
    """WiFi连接管理器"""

    def __init__(self, ssid, password):
        self.ssid = ssid
        self.password = password
        self.wlan = network.WLAN(network.STA_IF)
        
        # 先禁用WiFi，然后重新启用
        self.wlan.active(False)
        time.sleep(0.5)
        self.wlan.active(True)
        time.sleep(0.5)

    def connect(self, timeout=10):
        print(f"正在连接WiFi: {self.ssid}")
        
        # 先断开现有连接
        self.wlan.disconnect()
        time.sleep(1)
        
        # 尝试连接
        try:
            self.wlan.connect(self.ssid, self.password)
        except Exception as e:
            print(f"WiFi连接异常: {e}")
            return False

        start_time = time.time()
        while not self.wlan.isconnected():
            if time.time() - start_time > timeout:
                print("WiFi连接超时")
                return False
            time.sleep(0.5)

        ip = self.wlan.ifconfig()[0]
        print(f"WiFi连接成功! IP地址: {ip}")
        return True
    
    def is_connected(self):
        """检查WiFi是否仍然连接"""
        return self.wlan.isconnected()

    def get_ip(self):
        return self.wlan.ifconfig()[0] if self.wlan.isconnected() else None


class TCPServer:
    """TCP服务器"""

    def __init__(self, port=8080):
        self.port = port
        self.server_socket = None
        self.client_socket = None
        self.client_address = None
        self.is_connected = False

    def start(self):
        """启动TCP服务器"""
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind(("0.0.0.0", self.port))
            self.server_socket.listen(1)
            self.server_socket.setblocking(False)
            print(f"TCP服务器启动，监听端口: {self.port}")
            return True
        except Exception as e:
            print(f"TCP服务器启动失败: {e}")
            return False

    def accept_client(self):
        """接受客户端连接"""
        try:
            if not self.is_connected:
                self.server_socket.setblocking(False)
                try:
                    client, addr = self.server_socket.accept()
                    self.client_socket = client
                    self.client_address = addr
                    self.is_connected = True
                    print(f"客户端已连接: {addr}")
                    return True
                except:
                    return False
        except Exception as e:
            print(f"接受客户端连接失败: {e}")
        return False

    def send_data(self, data):
        """发送数据到客户端"""
        if self.is_connected and self.client_socket:
            try:
                # 将数据转换为JSON字符串
                json_data = json.dumps(data) + "\n"
                # 设置非阻塞模式，避免发送数据时阻塞
                self.client_socket.setblocking(False)
                try:
                    self.client_socket.send(json_data.encode("utf-8"))
                except OSError as e:
                    # 检查是否是连接断开错误
                    if e.args[0] in [104, 32, 54]:  # ECONNRESET, EPIPE, ECONNABORTED
                        print("客户端连接已断开")
                        self.disconnect()
                        return False
                    # 其他错误（如缓冲区满）可以忽略
                    pass
                return True
            except Exception as e:
                print(f"发送数据失败: {e}")
                self.disconnect()
                return False
        return False

    def disconnect(self):
        """断开客户端连接"""
        if self.client_socket:
            try:
                self.client_socket.close()
            except:
                pass
        self.client_socket = None
        self.client_address = None
        self.is_connected = False
        print("客户端已断开连接")

    def stop(self):
        """停止TCP服务器"""
        self.disconnect()
        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass
        print("TCP服务器已停止")


# 初始化UART九轴IMU传感器
# 使用指定的引脚配置
uart_accel = UARTAccelerometer(tx_pin=3, rx_pin=4, baudrate=115200)

# WiFi配置 - 请修改为您的WiFi信息
WIFI_SSID = "surtest"
WIFI_PASSWORD = "surtest123"
TCP_PORT = 8080

try:
    # 初始化UART九轴IMU传感器
    print("UART九轴IMU传感器初始化成功!")

    # 初始化WiFi连接 - 持续尝试直到成功
    wifi = WiFiManager(WIFI_SSID, WIFI_PASSWORD)
    tcp_server = None
    
    while not wifi.connect():
        print("WiFi连接失败，5秒后重试...")
        time.sleep(5)
    
    # WiFi连接成功，初始化TCP服务器
    tcp_server = TCPServer(TCP_PORT)
    if not tcp_server.start():
        print("TCP服务器启动失败")
        tcp_server = None

    # 初始化变量
    last_time = time.ticks_ms() / 1000.0
    vel_x, vel_y, vel_z = 0.0, 0.0, 0.0  # 速度（m/s）
    angle_x, angle_y, angle_z = 0.0, 0.0, 0.0  # 角度（rad）

    # 滤波器初始化
    accel_filter_x = MovingAverageFilter(10)
    accel_filter_y = MovingAverageFilter(10)
    accel_filter_z = MovingAverageFilter(10)
    gyro_filter_x = MovingAverageFilter(10)
    gyro_filter_y = MovingAverageFilter(10)
    gyro_filter_z = MovingAverageFilter(10)

    # 零点校准参数
    gyro_bias_x, gyro_bias_y, gyro_bias_z = 0.0, 0.0, 0.0
    accel_bias_x, accel_bias_y, accel_bias_z = 0.0, 0.0, 0.0

    # 静止检测参数
    motion_threshold = 0.1  # 加速度阈值 (m/s²)
    gyro_threshold = 0.01  # 陀螺仪阈值 (rad/s)
    still_counter = 0
    calibration_samples = 100
    is_calibrating = True

    print("等待TCP客户端连接...")
    
    # 等待客户端连接
    if tcp_server:
        while not tcp_server.is_connected:
            tcp_server.accept_client()
            # 检查WiFi连接状态
            if not wifi.is_connected():
                print("WiFi连接断开，尝试重新连接...")
                while not wifi.connect():
                    print("WiFi重连失败，5秒后重试...")
                    time.sleep(5)
                print("WiFi重新连接成功")
            time.sleep(0.1)
        print("客户端已连接，开始校准...")
    
    print("开始校准，请保持设备静止...")

    while True:
        try:
            # 获取当前时间并计算时间差
            current_time = time.ticks_ms() / 1000.0
            dt = current_time - last_time
            last_time = current_time

            # 更新传感器数据
            uart_accel.update()
            
            # 读取九轴传感器原始数据
            accel = uart_accel.raw_acceleration  # 原始加速度计 (m/s²)
            gyro = uart_accel.raw_gyro         # 原始陀螺仪 (rad/s)
            mag = uart_accel.raw_magnetic      # 原始磁力计 (μT)
            temp = uart_accel.temperature       # 温度 (°C)

            # 零点校准阶段
            if is_calibrating:
                if still_counter < calibration_samples:
                    gyro_bias_x += gyro[0]
                    gyro_bias_y += gyro[1]
                    gyro_bias_z += gyro[2]
                    accel_bias_x += accel[0]
                    accel_bias_y += accel[1]
                    accel_bias_z += accel[2]
                    still_counter += 1
                    # 每10次校准才打印一次，减少打印频率
                    if still_counter % 10 == 0:
                        print(f"校准中... {still_counter}/{calibration_samples}")
                    # 移除time.sleep和continue，让程序继续执行其他任务
                else:
                    gyro_bias_x /= calibration_samples
                    gyro_bias_y /= calibration_samples
                    gyro_bias_z /= calibration_samples
                    accel_bias_x /= calibration_samples
                    accel_bias_y /= calibration_samples
                    accel_bias_z /= calibration_samples
                    is_calibrating = False
                    print(f"校准完成!")
                    print(
                        f"陀螺仪零点偏移: X={gyro_bias_x:.4f}, Y={gyro_bias_y:.4f}, Z={gyro_bias_z:.4f}"
                    )
                    print(
                        f"加速度计零点偏移: X={accel_bias_x:.4f}, Y={accel_bias_y:.4f}, Z={accel_bias_z:.4f}"
                    )

            # 应用零点补偿
            gyro_corrected = (
                gyro[0] - gyro_bias_x,
                gyro[1] - gyro_bias_y,
                gyro[2] - gyro_bias_z,
            )
            accel_corrected = (
                accel[0] - accel_bias_x,
                accel[1] - accel_bias_y,
                accel[2] - accel_bias_z,
            )
    
            # 直接使用原始数据，不进行滤波处理
            # 滤波和平滑将由tauri-app应用程序处理
            accel_filtered = accel_corrected
            gyro_filtered = gyro_corrected
    
            # 简单静止检测（基于原始数据）
            accel_magnitude = math.sqrt(
                accel[0] ** 2 + accel[1] ** 2 + accel[2] ** 2
            )
            gyro_magnitude = math.sqrt(
                gyro[0] ** 2 + gyro[1] ** 2 + gyro[2] ** 2
            )
    
            is_still = (
                abs(accel_magnitude - 9.81) < motion_threshold
                and gyro_magnitude < gyro_threshold
            )
    
            # 计算磁力计的航向角
            heading = 180 * math.atan2(mag[1], mag[0]) / math.pi
            if heading < 0:
                heading += 360
            
            # 直接使用原始加速度数据，已经是m/s²
            accel_ms2 = accel

            # 检查TCP客户端连接状态
            if tcp_server:
                # 检查WiFi连接状态
                if not wifi.is_connected():
                    print("WiFi连接断开，尝试重新连接...")
                    tcp_server.disconnect()  # 断开TCP连接
                    while not wifi.connect():
                        print("WiFi重连失败，5秒后重试...")
                        time.sleep(5)
                    print("WiFi重新连接成功，等待客户端连接...")
                
                # 尝试接受新的客户端连接
                tcp_server.accept_client()
               
                # 只有在客户端连接时才发送数据
                if tcp_server.is_connected:
                    # 只发送九轴数据
                    sensor_data = {
                        "timestamp": time.ticks_ms(),
                        "acceleration": {
                            "x": accel_ms2[0],
                            "y": accel_ms2[1],
                            "z": accel_ms2[2],
                        },
                        "gyro": {
                            "x": gyro[0],
                            "y": gyro[1],
                            "z": gyro[2],
                        },
                        "magnetic": {
                            "x": mag[0],
                            "y": mag[1],
                            "z": mag[2],
                        },
                        "temperature": temp,
                        "is_still": is_still,
                    }

                    # 通过TCP发送数据
                    tcp_server.send_data(sensor_data)

            # 控制发送频率，降低到每100ms一次
            time.sleep(0.1)
            
        except Exception as e:
            print(f"主循环中发生错误: {e}")
            # 发生错误时等待一段时间后继续
            time.sleep(0.1)  # 减少错误恢复时间
            # 重新初始化时间
            last_time = time.ticks_ms() / 1000.0

except OSError as e:
    print(f"初始化失败: {e}")
except KeyboardInterrupt:
    print("程序已停止")
except Exception as e:
    print(f"发生错误: {e}")
finally:
    # 清理TCP连接
    if "tcp_server" in locals() and tcp_server:
        tcp_server.stop()
