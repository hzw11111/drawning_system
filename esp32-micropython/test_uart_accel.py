"""
测试UART加速度计驱动程序
"""

from machine import Pin
import time
from uart_accelerometer import UARTAccelerometer

# 初始化软件串口加速度计
# 注意：根据实际硬件连接修改引脚
uart_accel = UARTAccelerometer(tx_pin=3, rx_pin=4, baudrate=115200)

print("UART加速度计测试开始...")
print("请确保加速度计已正确连接到ESP32")

try:
    # 等待传感器稳定
    print("等待传感器稳定...")
    time.sleep(2)
    
    # 读取几次数据测试
    for i in range(10):
        # 读取加速度数据
        accel = uart_accel.acceleration
        gyro = uart_accel.gyro
        mag = uart_accel.magnetic
        temp = uart_accel.temperature
        
        print(f"=== 测试 {i+1}/10 ===")
        print(f"加速度 (m/s²): X={accel[0]:.3f}, Y={accel[1]:.3f}, Z={accel[2]:.3f}")
        print(f"陀螺仪 (rad/s): X={gyro[0]:.3f}, Y={gyro[1]:.3f}, Z={gyro[2]:.3f}")
        print(f"磁力计 (μT):   X={mag[0]:.3f}, Y={mag[1]:.3f}, Z={mag[2]:.3f}")
        print(f"温度 (°C):     {temp:.2f}")
        print("------------------------")
        
        time.sleep(0.5)
    
    print("测试完成!")
    
except Exception as e:
    print(f"测试过程中发生错误: {e}")
    import traceback
    traceback.print_exc()

finally:
    # 清理资源
    if 'uart_accel' in locals():
        uart_accel.__exit__(None, None, None)
    print("测试结束")