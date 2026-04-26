import serial
import struct
import time
import ctypes

# 使用 ctypes 定义与 C 语言距离结构体一致的内存对齐结构
class DistanceData(ctypes.LittleEndianStructure):
    _pack_ = 1  # 对应 __attribute__((packed)) 1字节对齐
    _fields_ = [
        ("header", ctypes.c_uint8),      # 包头，固定为0xBB
        ("dist_value", ctypes.c_float),  # 距离值，单位米
        ("at_center", ctypes.c_uint8),   # 是否在中心区域（1表示是，0表示否）
        ("allow_fire", ctypes.c_uint8)   # 是否允许触发（1表示允许，0表示不允许）
    ]

class SerialSender:


    def __init__(self, port_name='/dev/ttyACM0', baudrate=115200):
        self.port_name = port_name
        self.baudrate = baudrate
        self.serial_port = None

    def init_port(self):
        """初始化串口"""
        try:
            self.serial_port = serial.Serial(
                port=self.port_name,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,      # 8位数据位
                parity=serial.PARITY_NONE,      # 无奇偶校验
                stopbits=serial.STOPBITS_ONE,   # 1位停止位
                timeout=0.1                      # 非阻塞超时
            )
            print(f"串口初始化成功: {self.port_name} 波特率: {self.baudrate}")
            return True
        except serial.SerialException as e:
            print(f"无法打开串口 {self.port_name}: {e}")
            self.serial_port = None
            return False

    def send_data(self, dist_value: float, at_center: int = 1, allow_fire: int = 1):
        """
        按照 DistanceData 结构体的格式打包并发送数据
        基于 ctypes 将属性变量打包转换为底层定长小端字节流
        """
        if self.serial_port is None or not self.serial_port.is_open:
            # 尝试断线重连
            print("串口未打开，尝试重新连接...")
            if not self.init_port():
                return False

        try:
            # 实例化 C 语言结构体数据
            data_struct = DistanceData(
                header=0xBB,
                dist_value=float(dist_value),
                at_center=int(at_center),
                allow_fire=int(allow_fire)
            )
            
            # 强转获取结构体的无缝内存字节流并写入串口
            packed_data = bytes(data_struct)
            self.serial_port.write(packed_data)
            return True
        except Exception as e:
            print(f"串口发送失败: {e}")
            self.close()
            return False

    def close(self):
        if self.serial_port and self.serial_port.is_open:
            self.serial_port.close()
            self.serial_port = None


# 测试代码
if __name__ == '__main__':
    sender = SerialSender('/dev/ttyACM0', 115200)
    sender.init_port()
    
    # 模拟发送一个距离数据
    avg_mean_dist_test = 3.14159
    sender.send_data(avg_mean_dist_test, 1, 1)
    print(f"发送测试数据: {avg_mean_dist_test}")
    
    sender.close()