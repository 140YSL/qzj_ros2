#!/usr/bin/env python3
"""
set_pid.py
通过 SDO 设置 YZ-AIM 电机 PID/控制参数。
用法:
    交互式:  python3 set_pid.py <node_id>
    命令行:  python3 set_pid.py <node_id> <param_name> <value>

param_name 可选:
    velocity_kp   速度环比例系数 (0.0 ~ 10.0)
    velocity_ki   速度环积分时间 (2 ~ 2000 ms)
    position_kp   位置环比例系数 (60 ~ 30000)
    velocity_feed 速度前馈 (0.0 ~ 12.0 V/KRPM)
"""

import can
import sys
import time

OBJECTS = {
    'velocity_kp': {
        'index': 0x60F9, 'sub': 0x01,
        'name': '速度环比例系数', 'unit': '',
        'scale': 1000.0,      # 10.0 -> 10000
        'inv_scale': 0.001,
        'min': 0.0, 'max': 10.0,
    },
    'velocity_ki': {
        'index': 0x60F9, 'sub': 0x02,
        'name': '速度环积分时间', 'unit': 'ms',
        'scale': 1.0,
        'inv_scale': 1.0,
        'min': 2, 'max': 2000,
    },
    'position_kp': {
        'index': 0x60FB, 'sub': 0x01,
        'name': '位置环比例系数', 'unit': '',
        'scale': 1.0,
        'inv_scale': 1.0,
        'min': 60, 'max': 30000,
    },
    'velocity_feed': {
        'index': 0x60FB, 'sub': 0x02,
        'name': '速度前馈', 'unit': 'V/KRPM',
        'scale': 327.0,       # 1.0 -> 327
        'inv_scale': 1.0 / 327.0,
        'min': 0.0, 'max': 12.0,
    },
}


def build_sdo_write(node_id, index, subindex, raw_val, nbytes=2):
    """构建 SDO 写入帧 (2字节用 0x2B, 1字节用 0x2F, 4字节用 0x23)"""
    if nbytes == 2:
        cs = 0x2B
        data = [
            cs,
            index & 0xFF, (index >> 8) & 0xFF,
            subindex,
            raw_val & 0xFF, (raw_val >> 8) & 0xFF,
            0x00, 0x00
        ]
    elif nbytes == 4:
        cs = 0x23
        data = [
            cs,
            index & 0xFF, (index >> 8) & 0xFF,
            subindex,
            raw_val & 0xFF, (raw_val >> 8) & 0xFF,
            (raw_val >> 16) & 0xFF, (raw_val >> 24) & 0xFF
        ]
    else:
        cs = 0x2F
        data = [
            cs,
            index & 0xFF, (index >> 8) & 0xFF,
            subindex,
            raw_val & 0xFF, 0x00, 0x00, 0x00
        ]
    return can.Message(
        arbitration_id=0x600 + node_id,
        data=data,
        is_extended_id=False
    )


def send_sdo_write(bus, node_id, index, subindex, raw_val, nbytes=2, timeout=0.5):
    """发送 SDO 写入并等待 0x580+node_id 的 0x60 成功应答"""
    msg = build_sdo_write(node_id, index, subindex, raw_val, nbytes)
    bus.send(msg)
    t_start = time.time()
    while time.time() - t_start < timeout:
        rx = bus.recv(timeout=0.05)
        if rx and rx.arbitration_id == (0x580 + node_id):
            if len(rx.data) >= 1 and rx.data[0] == 0x60:
                return True
            elif len(rx.data) >= 1 and rx.data[0] == 0x80:
                return False
    return None


def set_param(bus, node_id, key, real_value):
    """设置单个参数，带范围校验"""
    cfg = OBJECTS[key]
    if not (cfg['min'] <= real_value <= cfg['max']):
        print(f"  [范围错误] {cfg['name']} {real_value} 超出 [{cfg['min']}, {cfg['max']}]")
        return False

    raw = int(round(real_value * cfg['scale']))
    ok = send_sdo_write(bus, node_id, cfg['index'], cfg['sub'], raw, 2)
    if ok is True:
        print(f"  [成功] {cfg['name']} = {real_value} {cfg['unit']}  (原始值: {raw})")
    elif ok is None:
        print(f"  [超时] {cfg['name']} 设置无应答")
    else:
        print(f"  [失败] {cfg['name']} 从机拒绝写入")
    return ok


def interactive_set(bus, node_id):
    print(f"\n===== 交互式设置 Node-ID: {node_id} =====")
    print("提示: 直接回车跳过该项\n")
    for key, cfg in OBJECTS.items():
        prompt = f"{cfg['name']} ({cfg['min']}~{cfg['max']} {cfg['unit']}) [回车跳过]: "
        val_str = input(prompt).strip()
        if not val_str:
            continue
        try:
            val = float(val_str)
            set_param(bus, node_id, key, val)
        except ValueError:
            print("  输入无效，跳过")


def main():
    if len(sys.argv) < 2:
        print("用法:")
        print("  交互式: python3 set_pid.py <node_id>")
        print("  命令行: python3 set_pid.py <node_id> <param> <value>")
        print("  param: velocity_kp | velocity_ki | position_kp | velocity_feed")
        sys.exit(1)

    node_id = int(sys.argv[1])

    try:
        bus = can.interface.Bus(channel='can0', bustype='socketcan')
    except Exception as e:
        print(f"打开 CAN 总线失败: {e}")
        sys.exit(1)

    if len(sys.argv) == 4:
        # 命令行模式
        param = sys.argv[2]
        value = float(sys.argv[3])
        if param not in OBJECTS:
            print(f"未知参数: {param}")
            sys.exit(1)
        set_param(bus, node_id, param, value)
    else:
        interactive_set(bus, node_id)

    print("\n注意: 若需掉电保存，请向对象 0x2614 写 1 并重新上电。")
    bus.shutdown()


if __name__ == '__main__':
    main()