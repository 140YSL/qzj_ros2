#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
远程控制服务：手机浏览器网页 -> FastAPI -> ros2 launch / 调用 start_traj 服务
运行前: source /opt/ros/jazzy/setup.bash && source ~/qzj_ros2/install/setup.bash
"""
import os
import re
import signal
import subprocess
import threading
import asyncio

import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import uvicorn

# ============ 配置区 ============
HTTP_PORT    = 8000
WORKSPACE    = "~/Desktop/qzj_ros2"
# LAUNCH_FILE  = "qzj_bringup qzj_start_all_fake.launch.py"
LAUNCH_FILE  = "qzj_bringup qzj_start_all.launch.py"
SERVICE_NAME = "/start_traj"
SERVICE_TIMEOUT = 10.0
LOG_PATH     = "/tmp/camera_launch.log"
# ===============================

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
SETUP_CMD = f"source /opt/ros/jazzy/setup.bash && source {WORKSPACE}/install/setup.bash"

camera_proc = None
proc_lock = threading.Lock()

# 允许的参数格式：只允许数字和空格，防止 shell 注入
LIST_PATTERN = re.compile(r"^[0-9 ]+$")

class LaunchArgs(BaseModel):
    bean_list: str = "None"     # 如 "0 1 2"，"None" 表示自动识别
    digit_list: str = "None"    # 如 "1 2 3 4 5"

# ---------------- ROS2 服务调用节点 ----------------
class TrajCaller(Node):
    def __init__(self):
        super().__init__("remote_traj_caller")
        self.cli = self.create_client(Trigger, SERVICE_NAME)

    def call_start_traj(self):
        if not self.cli.wait_for_service(timeout_sec=5.0):
            return False, f"服务 {SERVICE_NAME} 不可用（launch 是否已启动？）"
        future = self.cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=SERVICE_TIMEOUT)
        if not future.done():
            return False, f"调用 {SERVICE_NAME} 超时({SERVICE_TIMEOUT}s)"
        res = future.result()
        return res.success, res.message

rclpy.init()
traj_node = TrajCaller()

def _spin():
    rclpy.spin(traj_node)
threading.Thread(target=_spin, daemon=True).start()

# ---------------- FastAPI ----------------
app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE_DIR, "index.html"), "r", encoding="utf-8") as f:
        return f.read()

@app.post("/api/start_camera")
def start_camera(args: LaunchArgs):
    """启动 launch，可携带 bean_list / digit_list 参数"""
    global camera_proc

    # 参数安全校验：只能是数字+空格 或 "None"
    for name, val in (("bean_list", args.bean_list),
                      ("digit_list", args.digit_list)):
        if val != "None" and not LIST_PATTERN.match(val.strip()):
            return JSONResponse(
                {"ok": False, "msg": f"{name} 格式非法：只允许数字和空格"})

    with proc_lock:
        if camera_proc is not None and camera_proc.poll() is None:
            return JSONResponse({"ok": False, "msg": "launch 已在运行中，请勿重复启动"})

        bean_val  = args.bean_list.strip()
        digit_val = args.digit_list.strip()

        # 关键修复：使用双引号包裹参数值，避免 bash 单引号嵌套截断
        extra = f' bean_list:="{bean_val}" digit_list:="{digit_val}"'

        cmd = (f"export PYTHONUNBUFFERED=1; "
               f"{SETUP_CMD} && ros2 launch {LAUNCH_FILE}{extra}")

        # 清空旧日志
        open(LOG_PATH, "w").close()
        log_f = open(LOG_PATH, "a", buffering=1)

        # 关键修复：使用列表传参 + text=True，避免 shell=True 的引号二次解析
        camera_proc = subprocess.Popen(
            ["bash", "-c", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=os.setsid,
            bufsize=1
        )

        # 关键新增：守护线程实时将输出同时打印到终端 + 写入日志文件
        def _tee_output(proc, fh):
            try:
                for line in iter(proc.stdout.readline, ''):
                    if not line:
                        break
                    print(line, end='')   # 终端实时显示
                    fh.write(line)
                    fh.flush()
            finally:
                fh.close()

        threading.Thread(target=_tee_output, args=(camera_proc, log_f), daemon=True).start()

    msg = (f"已启动 launch（PID {camera_proc.pid}），"
           f"bean_list=[{bean_val}] digit_list=[{digit_val}]")
    return JSONResponse({"ok": True, "msg": msg})

@app.post("/api/stop_camera")
def stop_camera():
    global camera_proc
    with proc_lock:
        if camera_proc is None or camera_proc.poll() is not None:
            camera_proc = None
            return JSONResponse({"ok": False, "msg": "launch 未在运行"})
        os.killpg(os.getpgid(camera_proc.pid), signal.SIGINT)
        camera_proc = None
    return JSONResponse({"ok": True, "msg": "已向 launch 发送 Ctrl+C (SIGINT)"})

@app.post("/api/start_traj")
async def start_traj():
    ok, msg = await asyncio.to_thread(traj_node.call_start_traj)
    return JSONResponse({"ok": bool(ok), "msg": msg})

@app.get("/api/status")
def status():
    running = camera_proc is not None and camera_proc.poll() is None
    return {"camera_running": running}

@app.get("/api/launch_log")
def launch_log():
    try:
        with open(LOG_PATH, "r", errors="replace") as f:
            lines = f.readlines()
        return {"log": "".join(lines[-200:])}   # 增加显示行数到 200 行
    except FileNotFoundError:
        return {"log": "(暂无日志，请先按 start_all)"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=HTTP_PORT)
