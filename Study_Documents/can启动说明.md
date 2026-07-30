# 启动can口
```bash
sudo ip link set can0 up type can bitrate 1000000
```

# 开启candump监控can口
```bash
candump -t d -D -x can0  
```

# 开启candump监控can口并过滤掉来自电机心跳的消息，0x7XX
```bash
# 更简洁：只排除 700-77F 范围
candump -t d -D -x can0 | grep -v "  7[0-7][0-9A-F]   "

```

# 给所有程序开sudo 的串口权限
```bash
sudo chmod 666 /dev/ttyUSB0
```
