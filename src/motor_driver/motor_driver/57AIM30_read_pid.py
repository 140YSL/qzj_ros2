#!/usr/bin/env python3
"""
read_pid.py
通过 SDO 读取 YZ-AIM 电机在绝对位置模式下的 PID/控制参数。
默认读取 Node-ID 3,4（YZ-AIM 电机）。
用法:
    python3 read_pid.py          # 读取 3,4
    python3 read_pid.py 3,4      # 指定 ID
"""

import can
import sys
import time

# 对象字典定义（依据手册第 11 页）
OBJECTS = {
    'velocity_kp': {
        'index': 0x60F9, 'sub': 0x01,
        'name': '速度环比例系数', 'unit': '',
        'scale': 0.001,  # 10000 -> 10.0
    },
    'velocity_ki': {
        'index': 0x60F9, 'sub': 0x02,
        'name': '速度环积分时间', 'unit': 'ms',
        'scale': 1.0,
    },
    'position_kp': {
        'index': 0x60FB, 'sub': 0x01,
        'name': '位置环比例系数', 'unit': '',
        'scale': 1.0,
    },
    'velocity_feed': {
        'index': 0x60FB, 'sub': 0x02,
        'name': '速度前馈', 'unit': 'V/KRPM',
        'scale': 1.0 / 327.0,  # 327 -> 1.0
    },
}


def build_sdo_read(node_id, index, subindex):
    """构建 SDO 读取请求帧 (CS=0x40)"""
    data = [
        0x40,
        index & 0xFF, (index >> 8) & 0xFF,
        subindex,
        0x00, 0x00, 0x00, 0x00
    ]
    return can.Message(
        arbitration_id=0x600 + node_id,
        data=data,
        is_extended_id=False
    )


def parse_sdo_reply(msg):
    """解析 SDO 回复，返回原始整数值"""
    if msg is None or len(msg.data) < 8:
        return None
    d = msg.data
    cs = d[0]
    # 0x4B = 2 字节回复，0x43 = 4 字节回复
    if cs == 0x4B:
        raw = d[4] | (d[5] << 8)
    elif cs == 0x43:
        raw = d[4] | (d[5] << 8) | (d[6] << 16) | (d[7] << 24)
    elif cs == 0x4F:
        raw = d[4]
    elif cs == 0x80:
        return 'error'
    else:
        return None
    return raw


def read_sdo(bus, node_id, index, subindex, timeout=0.5):
    """发送 SDO 读取并等待 0x580+node_id 回复"""
    msg = build_sdo_read(node_id, index, subindex)
    bus.send(msg)
    t_start = time.time()
    while time.time() - t_start < timeout:
        rx = bus.recv(timeout=0.05)
        if rx and rx.arbitration_id == (0x580 + node_id):
            return parse_sdo_reply(rx)
    return None


def read_all_pid(bus, node_ids):
    for node in node_ids:
        print(f"\n========== Node-ID: {node} ==========")
        for key, cfg in OBJECTS.items():
            result = read_sdo(bus, node, cfg['index'], cfg['sub'])
            if result is None:
                print(f"  [超时] {cfg['name']}: 未收到 SDO 回复")
            elif result == 'error':
                print(f"  [错误] {cfg['name']}: 从机返回 SDO 错误码")
            else:
                real_val = result * cfg['scale']
                print(f"  {cfg['name']}: {real_val:.3f} {cfg['unit']}  (原始值: {result})")


def main():
    node_ids = [3, 4]
    if len(sys.argv) > 1:
        node_ids = [int(x.strip()) for x in sys.argv[1].split(',')]

    try:
        bus = can.interface.Bus(channel='can0', bustype='socketcan')
    except Exception as e:
        print(f"打开 CAN 总线失败: {e}")
        print("提示: sudo ip link set can0 up type can bitrate 1000000")
        sys.exit(1)

    print(f"目标 Node-ID: {node_ids}")
    read_all_pid(bus, node_ids)
    bus.shutdown()


if __name__ == '__main__':
    main()