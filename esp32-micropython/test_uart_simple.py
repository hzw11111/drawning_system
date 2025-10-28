"""
简单的UART测试程序
用于测试UART通信是否正常
"""

from machine import UART, Pin
import time

# 初始化UART
print("初始化UART...")
uart = UART(1, baudrate=115200, tx=3, rx=4, timeout=10)
print(f"UART初始化完成: {uart}")

# 测试发送数据
print("\n测试发送数据...")
test_data = b"Hello from ESP32!\n"
bytes_sent = uart.write(test_data)
print(f"发送了 {bytes_sent} 字节")

# 等待接收数据
print("\n等待接收数据...")
for i in range(10):
    available = uart.any()
    if available > 0:
        data = uart.read(available)
        print(f"接收到 {len(data)} 字节: {data}")
    else:
        print(f"第 {i+1} 次检查: 没有数据")
    time.sleep(1)

print("\n测试完成")
