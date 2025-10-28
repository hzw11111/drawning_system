"""
MicroPython UART driver for 9-axis IMU sensor
基于UART通信的九轴IMU传感器驱动程序
基于C++示例代码的协议实现
"""

from machine import UART, Pin
import time
import struct
import json

class UARTAccelerometer:
    """基于UART的九轴IMU传感器驱动程序"""
    
    def __init__(self, tx_pin=3, rx_pin=4, baudrate=115200):
        """
        初始化UART九轴IMU传感器
        
        Args:
            tx_pin: 发送引脚 (默认GPIO3)
            rx_pin: 接收引脚 (默认GPIO4)
            baudrate: 波特率 (默认115200)
        """
        # 使用UART1作为软件串口，配置到指定GPIO引脚
        try:
            self.uart = UART(1, baudrate=baudrate, tx=tx_pin, rx=rx_pin, timeout=10)
            print(f"UART初始化成功: TX={tx_pin}, RX={rx_pin}, 波特率={baudrate}")
        except Exception as e:
            print(f"UART初始化失败: {e}")
            raise
        
        # 传感器数据存储 - 只保留九轴数据
        self.accel_data = [0.0, 0.0, 0.0]    # 加速度数据 (m/s²)
        self.gyro_data = [0.0, 0.0, 0.0]     # 陀螺仪数据 (rad/s)
        self.mag_data = [0.0, 0.0, 0.0]      # 磁力计数据 (μT)
        self.temp_data = 0.0                   # 温度数据 (°C)
        
        # 帧头定义 (对应C++示例)
        self.FRAME_HEAD1 = 0x7E
        self.FRAME_HEAD2 = 0x23
        
        # 功能码定义 (对应C++示例)
        self.IMU_FUNC_VERSION = 0x01
        self.IMU_FUNC_RAW_ACCEL = 0x04
        self.IMU_FUNC_RAW_GYRO = 0x0A
        self.IMU_FUNC_RAW_MAG = 0x10
        self.IMU_FUNC_QUAT = 0x16
        self.IMU_FUNC_EULER = 0x26
        self.IMU_FUNC_BARO = 0x32
        self.IMU_FUNC_CALIB_IMU = 0x70
        self.IMU_FUNC_CALIB_MAG = 0x71
        self.IMU_FUNC_CALIB_BARO = 0x72
        self.IMU_FUNC_CALIB_TEMP = 0x73
        self.IMU_FUNC_REQUEST_DATA = 0x80
        self.IMU_FUNC_RETURN_STATE = 0x81
        self.IMU_FUNC_RESET_FLASH = 0xA0
        
        # 接收缓冲区
        self.rx_buffer = bytearray()
        
        # 初始化传感器
        self._init_sensor()
    
    def _init_sensor(self):
        """初始化传感器"""
        print("开始初始化传感器...")
        time.sleep(0.5)  # 增加延时，确保传感器准备就绪
        
        # 发送多次请求命令，确保传感器接收到
        for i in range(3):
            print(f"发送初始化命令 {i+1}/3")
            self._send_command(self.IMU_FUNC_REQUEST_DATA, [self.IMU_FUNC_RAW_ACCEL, 0x00])
            time.sleep(0.2)
        
        print("传感器初始化完成")
    
    def _send_command(self, function, params=None):
        """发送命令到传感器 (对应C++示例中的IMU_UART_SendCommand)"""
        if params is None:
            params = []
        
        if len(params) > 3:
            return False
        
        # 构建帧: 帧头1 + 帧头2 + 长度 + 功能码 + 参数 + 校验和
        frame = bytearray([self.FRAME_HEAD1, self.FRAME_HEAD2])
        
        frame_len = 4 + len(params) + 1  # 帧头2字节 + 长度1字节 + 功能码1字节 + 参数 + 校验1字节
        frame.append(frame_len)
        frame.append(function)
        
        # 添加参数
        for param in params:
            frame.append(param & 0xFF)
        
        # 计算校验和 (对应C++示例中的校验算法)
        checksum = 0
        for i in range(frame_len - 1):
            checksum = (checksum + frame[i]) & 0xFF
        frame.append(checksum)
        
        # 发送数据
        try:
            bytes_sent = self.uart.write(frame)
            return True
        except Exception as e:
            print(f"发送命令失败: {e}")
            return False
    
    def _parse_frame_data(self, frame_function, frame_data):
        """解析数据帧 - 只处理九轴数据"""
        try:
            if frame_function == self.IMU_FUNC_RAW_ACCEL:
                # 解析原始加速度、陀螺仪和磁力计数据 (对应C++示例)
                if len(frame_data) >= 18:
                    # 加速度数据 (16位整数，转换为m/s²)
                    accel_ratio = 16.0 / 32767.0
                    self.accel_data[0] = struct.unpack('<h', frame_data[0:2])[0] * accel_ratio
                    self.accel_data[1] = struct.unpack('<h', frame_data[2:4])[0] * accel_ratio
                    self.accel_data[2] = struct.unpack('<h', frame_data[4:6])[0] * accel_ratio
                    
                    # 陀螺仪数据 (16位整数，转换为rad/s)
                    deg_to_rad = 3.14159265358979323846 / 180.0
                    gyro_ratio = (2000.0 / 32767.0) * deg_to_rad
                    self.gyro_data[0] = struct.unpack('<h', frame_data[6:8])[0] * gyro_ratio
                    self.gyro_data[1] = struct.unpack('<h', frame_data[8:10])[0] * gyro_ratio
                    self.gyro_data[2] = struct.unpack('<h', frame_data[10:12])[0] * gyro_ratio
                    
                    # 磁力计数据 (16位整数，转换为μT)
                    mag_ratio = 800.0 / 32767.0
                    self.mag_data[0] = struct.unpack('<h', frame_data[12:14])[0] * mag_ratio
                    self.mag_data[1] = struct.unpack('<h', frame_data[14:16])[0] * mag_ratio
                    self.mag_data[2] = struct.unpack('<h', frame_data[16:18])[0] * mag_ratio
                    
            elif frame_function == self.IMU_FUNC_BARO:
                # 只解析温度数据
                if len(frame_data) >= 16:
                    self.temp_data = struct.unpack('<f', frame_data[4:8])[0]   # temperature
                    
        except Exception as e:
            print(f"解析帧数据时发生错误: {e}")
            return False
        
        return True
    
    def update(self):
        """更新传感器数据 (对应C++示例中的IMU_UART_Process)"""
        try:
            # 读取UART数据到缓冲区
            available = self.uart.any()
            if available > 0:
                data = self.uart.read(available)
                if data:
                    # 将新数据添加到接收缓冲区 (对应C++示例中的IMU_UART_RxBytes)
                    self.rx_buffer.extend(data)
            
            # 限制缓冲区大小，防止内存溢出
            if len(self.rx_buffer) > 512:
                self.rx_buffer = self.rx_buffer[-256:]  # 保留最后256字节
            
            # 处理接收缓冲区中的数据 (对应C++示例中的状态机)
            self._process_rx_buffer()
                
        except Exception as e:
            print(f"更新传感器数据时发生错误: {e}")
            # 重置状态机
            self.rx_state = 0
            self.rx_buffer = bytearray()
    
    def _process_rx_buffer(self):
        """处理接收缓冲区 (对应C++示例中的状态机逻辑)"""
        # 状态机状态
        RX_STATE_EXPECT_HEAD1 = 0
        RX_STATE_EXPECT_HEAD2 = 1
        RX_STATE_EXPECT_LENGTH = 2
        RX_STATE_EXPECT_FUNCTION = 3
        RX_STATE_COLLECT_DATA = 4
        
        if not hasattr(self, 'rx_state'):
            self.rx_state = RX_STATE_EXPECT_HEAD1
        if not hasattr(self, 'frame_length'):
            self.frame_length = 0
        if not hasattr(self, 'frame_function'):
            self.frame_function = 0
        if not hasattr(self, 'frame_buffer'):
            self.frame_buffer = bytearray()
        if not hasattr(self, 'frame_index'):
            self.frame_index = 0
        
        while len(self.rx_buffer) > 0:
            # 修复bytearray没有pop方法的问题
            current_byte = self.rx_buffer[0]
            self.rx_buffer = self.rx_buffer[1:]
            
            if self.rx_state == RX_STATE_EXPECT_HEAD1:
                if current_byte == self.FRAME_HEAD1:
                    self.rx_state = RX_STATE_EXPECT_HEAD2
                else:
                    self.rx_state = RX_STATE_EXPECT_HEAD1
                    
            elif self.rx_state == RX_STATE_EXPECT_HEAD2:
                if current_byte == self.FRAME_HEAD2:
                    self.rx_state = RX_STATE_EXPECT_LENGTH
                else:
                    self.rx_state = RX_STATE_EXPECT_HEAD1
                    
            elif self.rx_state == RX_STATE_EXPECT_LENGTH:
                self.frame_length = current_byte
                self.rx_state = RX_STATE_EXPECT_FUNCTION
                
            elif self.rx_state == RX_STATE_EXPECT_FUNCTION:
                self.frame_function = current_byte
                self.frame_index = 0
                self.frame_buffer = bytearray()
                self.rx_state = RX_STATE_COLLECT_DATA
                
            elif self.rx_state == RX_STATE_COLLECT_DATA:
                data_length = self.frame_length - 4 if self.frame_length >= 4 else 0
                if data_length == 0 or data_length > 64:
                    self.rx_state = RX_STATE_EXPECT_HEAD1
                    continue
                
                self.frame_buffer.append(current_byte)
                self.frame_index += 1
                
                if self.frame_index >= data_length:
                    # 验证校验和 (对应C++示例中的校验逻辑)
                    calculated_checksum = (self.FRAME_HEAD1 + self.FRAME_HEAD2 + 
                                         self.frame_length + self.frame_function) & 0xFF
                    for i in range(data_length - 1):
                        calculated_checksum = (calculated_checksum + self.frame_buffer[i]) & 0xFF
                    
                    received_checksum = self.frame_buffer[data_length - 1]
                    
                    if calculated_checksum == received_checksum:
                        # 校验成功，解析数据
                        frame_data = self.frame_buffer[:data_length - 1]  # 去掉校验字节
                        self._parse_frame_data(self.frame_function, frame_data)
                    
                    self.rx_state = RX_STATE_EXPECT_HEAD1
            else:
                self.rx_state = RX_STATE_EXPECT_HEAD1
    
    @property
    def acceleration(self):
        """返回加速度数据 (m/s²)"""
        return tuple(self.accel_data)
    
    @property
    def gyro(self):
        """返回陀螺仪数据 (rad/s)"""
        return tuple(self.gyro_data)
    
    @property
    def magnetic(self):
        """返回磁力计数据 (μT)"""
        return tuple(self.mag_data)
    
    @property
    def temperature(self):
        """返回温度数据 (°C)"""
        return self.temp_data
    
    # 为了兼容现有代码，保留原有的属性名
    @property
    def raw_acceleration(self):
        """返回原始加速度数据 (m/s²) - 兼容性接口"""
        return tuple(self.accel_data)
    
    @property
    def raw_gyro(self):
        """返回原始陀螺仪数据 (rad/s) - 兼容性接口"""
        return tuple(self.gyro_data)
    
    @property
    def raw_magnetic(self):
        """返回原始磁力计数据 (μT) - 兼容性接口"""
        return tuple(self.mag_data)
    
    def __enter__(self):
        return self
    
    def __exit__(self, exception_type, exception_value, traceback):
        # 清理资源
        if self.uart:
            self.uart.deinit()