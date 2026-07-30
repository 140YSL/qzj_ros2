#!/usr/bin/env python3
"""
Standalone 57AIM30 CANopen controller extracted from motor.py.

This file keeps the CAN bus wrapper, SDO/PDO protocol packing helpers, and
the DS402-style controller logic in one self-contained module.

Default runtime settings target a Linux SocketCAN device on can0:

    python3 57AIM30_Controller.py

The built-in demo sequence does:
1. Move node 1 to absolute position 0 mm at 100 RPM.
2. Move right 100 mm.
3. Move left 100 mm.
4. Move back to 0 mm.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import logging
import math
import struct
import threading
import time
from typing import Iterable, Optional

try:
    import can
except ImportError:  # pragma: no cover
    can = None


LOGGER = logging.getLogger(__name__)
DEFAULT_PULSES_PER_REV = 32768


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def le_u16(value: int) -> bytes:
    return struct.pack("<H", int(value) & 0xFFFF)


def le_u32(value: int) -> bytes:
    return struct.pack("<I", int(value) & 0xFFFFFFFF)


def le_i16(value: int) -> bytes:
    return struct.pack("<h", int(clamp(value, -32768, 32767)))


def le_i32(value: int) -> bytes:
    return struct.pack("<i", int(clamp(value, -2147483648, 2147483647)))


def from_le_u16(data: bytes) -> int:
    return struct.unpack("<H", data[:2])[0]


def from_le_i32(data: bytes) -> int:
    return struct.unpack("<i", data[:4])[0]


@dataclass
class CANBusConfig:
    interface: str = "socketcan"
    channel: str = "can0"
    bitrate: int = 1000000
    receive_own_messages: bool = False


class CANBus:
    """Thin wrapper around python-can."""

    def __init__(self, config: CANBusConfig) -> None:
        if can is None:
            raise RuntimeError("python-can is not installed. Run: pip install python-can")
        self.config = config
        self._send_lock = threading.Lock()
        self.bus = can.Bus(
            interface=config.interface,
            channel=config.channel,
            bitrate=config.bitrate,
            receive_own_messages=config.receive_own_messages,
        )

    def send(self, arbitration_id: int, data: Iterable[int] | bytes) -> None:
        msg = can.Message(
            arbitration_id=arbitration_id,
            data=bytes(data),
            is_extended_id=False,
        )
        with self._send_lock:
            self.bus.send(msg)

    def recv(self, timeout: float = 0.0):
        return self.bus.recv(timeout)

    def shutdown(self) -> None:
        self.bus.shutdown()


class SDOAbortError(RuntimeError):
    pass


@dataclass
class CANopen402Config:
    node_id: int
    name: str = ""
    # Use 1.0 when passing raw pulse values. The turns helpers below convert
    # turns to pulses using pulses_per_rev before entering this scale.
    position_factor: float = 1.0
    # Use 1.0 when velocity commands are already in RPM.
    velocity_factor: float = 1.0
    pulses_per_rev: int = DEFAULT_PULSES_PER_REV
    wheel_diameter_mm: float = 27.0
    mode_of_operation: int = 1
    target_transport: str = "sdo"
    default_profile_velocity: float = 100.0
    absolute_position: bool = True
    disable_rpdo1_on_start: bool = True
    enable_vendor_output_on_start: bool = False
    sdo_timeout_sec: float = 0.2
    sdo_retry_attempts: int = 3
    sdo_retry_delay_sec: float = 0.05
    enable_on_start: bool = True
    start_node_on_start: bool = True


@dataclass
class CANopen402State:
    actual_position: float = 0.0
    actual_velocity: float = 0.0
    statusword: int = 0
    online: bool = False
    last_update_time: float = 0.0
    has_position: bool = False
    has_velocity: bool = False
    has_statusword: bool = False

    @property
    def target_reached(self) -> bool:
        return bool(self.statusword & (1 << 10))

    @property
    def fault(self) -> bool:
        return bool(self.statusword & (1 << 3))

    @property
    def operation_enabled(self) -> bool:
        return bool(self.statusword & (1 << 2))


class CANopen402Motor:
    """
    57AIM30 CANopen helper based on the DS402-style sequence already used in
    motor.py.
    """

    DEVICE_TYPE = 0x1000
    RPDO1_COMMUNICATION = 0x1400
    VENDOR_OUTPUT_ENABLE = 0x2600
    SPECIAL_FUNCTION = 0x2619
    CAN_SYNC_CONTROL = 0x261C
    CONTROLWORD = 0x6040
    STATUSWORD = 0x6041
    MODE_OF_OPERATION = 0x6060
    ACTUAL_POSITION = 0x6064
    ACTUAL_VELOCITY = 0x606C
    TARGET_POSITION = 0x607A
    PROFILE_VELOCITY = 0x6081
    PROFILE_ACCELERATION = 0x6083
    TARGET_VELOCITY = 0x60FF
    HOMING_METHOD = 0x6098

    CONTROL_ENABLE_OPERATION = 0x000F
    CONTROL_ABSOLUTE_IMMEDIATE = 0x002F
    CONTROL_RELATIVE_PREPARE = 0x004F
    CONTROL_RELATIVE_START = 0x005F
    CONTROL_STOP = 0x010F

    MODE_POSITION = 1
    MODE_VELOCITY = 3
    MODE_HOMING = 6
    MODE_INTERPOLATION = 7

    def __init__(self, config: CANopen402Config, bus: CANBus) -> None:
        if not 1 <= config.node_id <= 127:
            raise ValueError("CANopen node_id must be in 1..127")
        if config.wheel_diameter_mm <= 0.0:
            raise ValueError("wheel_diameter_mm must be > 0")
        if config.sdo_retry_attempts < 1:
            raise ValueError("sdo_retry_attempts must be >= 1")
        if config.sdo_retry_delay_sec < 0.0:
            raise ValueError("sdo_retry_delay_sec must be >= 0")
        valid_transports = {
            "sdo",
            "pdo",
            "pdo_position",
            "pdo_velocity",
            "pdo_sync_position",
        }
        if config.target_transport not in valid_transports:
            raise ValueError(f"target_transport must be one of {sorted(valid_transports)}")
        self.config = config
        self.bus = bus
        self.state = CANopen402State()
        self._position_pdo_armed = False

    @property
    def node_id(self) -> int:
        return self.config.node_id

    def nmt_start(self) -> None:
        self.bus.send(0x000, bytes([0x01, self.node_id]))

    def nmt_pre_operational(self) -> None:
        self.bus.send(0x000, bytes([0x80, self.node_id]))

    def send_sync(self) -> None:
        self.bus.send(0x080, b"")

    def initialize(self) -> None:
        if self.config.start_node_on_start:
            self.nmt_pre_operational()
            time.sleep(0.02)

        if self.config.disable_rpdo1_on_start:
            self.disable_rpdo1()

        if self.config.start_node_on_start:
            self.nmt_start()
            time.sleep(0.02)

        if self.config.enable_vendor_output_on_start:
            self.sdo_write_u16(self.VENDOR_OUTPUT_ENABLE, 0, 1)

        if self.config.enable_on_start:
            self.configure_mode(self.config.mode_of_operation)

    def disable_rpdo1(self) -> None:
        disabled_cob_id = 0x80000000 | (0x200 + self.node_id)
        self.sdo_write_u32(self.RPDO1_COMMUNICATION, 1, disabled_cob_id)

    def configure_mode(self, mode: int) -> None:
        self.sdo_write_i8(self.MODE_OF_OPERATION, 0, mode)
        if mode == self.MODE_POSITION:
            velocity = self._device_velocity(self.config.default_profile_velocity)
            self.sdo_write_i32(self.PROFILE_VELOCITY, 0, abs(velocity))
            self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_ENABLE_OPERATION)
            if self.config.absolute_position:
                self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_ABSOLUTE_IMMEDIATE)
                self._position_pdo_armed = True
        elif mode == self.MODE_VELOCITY:
            self.sdo_write_i32(self.TARGET_VELOCITY, 0, 0)
            self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_ENABLE_OPERATION)
        elif mode in (self.MODE_HOMING, self.MODE_INTERPOLATION):
            self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_ENABLE_OPERATION)

    def enable_drive(self) -> None:
        self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_ENABLE_OPERATION)

    def quick_stop(self) -> None:
        self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_STOP, wait_response=False)

    def disable_voltage(self) -> None:
        self.sdo_write_u16(self.CONTROLWORD, 0, 0x0000, wait_response=False)

    def set_profile_velocity(self, rpm: float) -> None:
        device_velocity = abs(self._device_velocity(rpm))
        self.sdo_write_i32(self.PROFILE_VELOCITY, 0, device_velocity)

    def set_target(self, position: float, velocity: float = 0.0) -> None:
        device_position = self._device_position(position)
        device_velocity = self._device_velocity(
            velocity if velocity != 0.0 else self.config.default_profile_velocity
        )
        transport = self.config.target_transport

        if transport in ("pdo", "pdo_position"):
            self._send_position_rpdo2(device_position, device_velocity)
            return
        if transport == "pdo_velocity":
            self._send_velocity_rpdo3(self._device_velocity(velocity))
            return
        if transport == "pdo_sync_position":
            self._send_sync_position_rpdo4(device_position)
            return

        if self.config.mode_of_operation == self.MODE_VELOCITY:
            self._set_velocity_sdo(self._device_velocity(velocity))
        elif self.config.absolute_position:
            self._set_absolute_position_sdo(device_position, device_velocity)
        else:
            self._set_relative_position_sdo(device_position, device_velocity)

    def set_absolute_position(self, target_pulses: int, rpm: float) -> None:
        self.config.mode_of_operation = self.MODE_POSITION
        self.config.absolute_position = True
        self._set_absolute_position_sdo(target_pulses, self._device_velocity(rpm))

    def set_absolute_position_turns(self, target_turns: float, rpm: float) -> None:
        self.set_absolute_position(self.turns_to_pulses(target_turns), rpm)

    def move_to_turns(self, target_turns: float, rpm: float) -> None:
        self.set_absolute_position_turns(target_turns, rpm)

    def turns_to_pulses(self, turns: float) -> int:
        return int(round(turns * self.config.pulses_per_rev))

    def pulses_to_turns(self, pulses: int) -> float:
        return pulses / float(self.config.pulses_per_rev)

    def wheel_circumference_mm(self) -> float:
        return math.pi * self.config.wheel_diameter_mm

    def mm_to_turns(self, position_mm: float) -> float:
        return position_mm / self.wheel_circumference_mm()

    def turns_to_mm(self, turns: float) -> float:
        return turns * self.wheel_circumference_mm()

    def pulses_to_mm(self, pulses: int) -> float:
        return self.turns_to_mm(self.pulses_to_turns(pulses))

    def mm_to_pulses(self, position_mm: float) -> int:
        return self.turns_to_pulses(self.mm_to_turns(position_mm))

    def _cached_position_pulses(self) -> Optional[int]:
        if not self.state.has_position:
            return None
        return int(round(self.state.actual_position))

    def try_read_statusword(
        self,
        context: str,
        fallback_to_cache: bool = False,
    ) -> Optional[int]:
        try:
            return self.read_statusword()
        except TimeoutError as exc:
            self.state.online = False
            attempts = self.config.sdo_retry_attempts
            if fallback_to_cache and self.state.has_statusword:
                LOGGER.warning(
                    "%s: SDO statusword read failed after %d attempts on node %s; "
                    "using cached statusword=0x%04X (%s)",
                    context,
                    attempts,
                    self.node_id,
                    self.state.statusword,
                    exc,
                )
                return self.state.statusword
            LOGGER.warning(
                "%s: SDO statusword read failed after %d attempts on node %s: %s",
                context,
                attempts,
                self.node_id,
                exc,
            )
            return None

    def try_read_actual_position(
        self,
        context: str,
        fallback_to_cache: bool = True,
    ) -> Optional[int]:
        try:
            return self.read_actual_position()
        except TimeoutError as exc:
            self.state.online = False
            attempts = self.config.sdo_retry_attempts
            cached_position = self._cached_position_pulses()
            if fallback_to_cache and cached_position is not None:
                LOGGER.warning(
                    "%s: SDO position read failed after %d attempts on node %s; "
                    "using cached position=%s pulses (%s)",
                    context,
                    attempts,
                    self.node_id,
                    cached_position,
                    exc,
                )
                return cached_position
            LOGGER.warning(
                "%s: SDO position read failed after %d attempts on node %s: %s",
                context,
                attempts,
                self.node_id,
                exc,
            )
            return None

    def read_statusword(self) -> int:
        statusword = self.sdo_read_u16(self.STATUSWORD, 0)
        self.state.statusword = statusword
        self.state.online = True
        self.state.last_update_time = time.monotonic()
        self.state.has_statusword = True
        return statusword

    def read_actual_position(self) -> int:
        position = self.sdo_read_i32(self.ACTUAL_POSITION, 0)
        self.state.actual_position = position
        self.state.online = True
        self.state.last_update_time = time.monotonic()
        self.state.has_position = True
        return position

    def read_actual_position_turns(self) -> float:
        return self.pulses_to_turns(self.read_actual_position())

    def read_actual_position_mm(self) -> float:
        return self.pulses_to_mm(self.read_actual_position())

    def read_actual_velocity(self) -> int:
        velocity = self.sdo_read_i32(self.ACTUAL_VELOCITY, 0)
        self.state.actual_velocity = velocity
        self.state.online = True
        self.state.last_update_time = time.monotonic()
        self.state.has_velocity = True
        return velocity

    def wait_target_reached(
        self,
        timeout: float,
        poll_interval: float = 0.05,
    ) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            statusword = self.try_read_statusword(
                "Wait target reached",
                fallback_to_cache=False,
            )
            if statusword is None:
                time.sleep(poll_interval)
                continue
            if statusword & (1 << 3):
                raise RuntimeError(
                    f"Drive fault detected on node {self.node_id}: statusword=0x{statusword:04X}"
                )
            if statusword & (1 << 10):
                return True
            time.sleep(poll_interval)
        return False

    def move_and_wait_position(
        self,
        target_position_mm: float,
        rpm: float,
        timeout: Optional[float] = None,
        poll_interval: float = 0.05,
    ) -> float:
        current_pulses = self.try_read_actual_position(
            "Read current position before move",
            fallback_to_cache=True,
        )
        current_position_mm = (
            self.pulses_to_mm(current_pulses) if current_pulses is not None else float("nan")
        )
        current_turns = self.pulses_to_turns(current_pulses) if current_pulses is not None else 0.0
        target_turns = self.mm_to_turns(target_position_mm)
        target_pulses = self.mm_to_pulses(target_position_mm)

        if timeout is None:
            if current_pulses is not None:
                timeout = estimate_motion_timeout(target_turns - current_turns, rpm)
            else:
                timeout = max(estimate_motion_timeout(target_turns, rpm), 10.0)

        LOGGER.info(
            "Move node %s: current=%.3f mm target=%.3f mm target_pulses=%s rpm=%.1f timeout=%.1fs",
            self.node_id,
            current_position_mm,
            target_position_mm,
            target_pulses,
            rpm,
            timeout,
        )

        self.set_absolute_position(target_pulses, rpm)
        reached = self.wait_target_reached(timeout=timeout, poll_interval=poll_interval)
        final_pulses = self.try_read_actual_position(
            "Read final position after move",
            fallback_to_cache=True,
        )
        final_position_mm = self.pulses_to_mm(final_pulses) if final_pulses is not None else float("nan")

        if not reached:
            LOGGER.warning(
                "Node %s did not confirm target %.3f mm within %.1fs. final_position=%.3f mm",
                self.node_id,
                target_position_mm,
                timeout,
                final_position_mm,
            )

        return final_position_mm

    def handle_message(
        self,
        arbitration_id: int,
        data: bytes,
        now: Optional[float] = None,
    ) -> bool:
        now = time.monotonic() if now is None else now

        if arbitration_id in (0x180 + self.node_id, 0x280 + self.node_id, 0x480 + self.node_id):
            if len(data) < 6:
                return False
            self.state.actual_position = from_le_i32(data[0:4]) / self.config.position_factor
            self.state.statusword = from_le_u16(data[4:6])
            self.state.online = True
            self.state.last_update_time = now
            self.state.has_position = True
            self.state.has_statusword = True
            return True

        if arbitration_id == 0x380 + self.node_id:
            if len(data) < 8:
                return False
            self.state.actual_position = from_le_i32(data[0:4]) / self.config.position_factor
            self.state.actual_velocity = from_le_i32(data[4:8]) / self.config.velocity_factor
            self.state.online = True
            self.state.last_update_time = now
            self.state.has_position = True
            self.state.has_velocity = True
            return True

        return False

    def sdo_write_i8(
        self,
        index: int,
        subindex: int,
        value: int,
        wait_response: bool = True,
    ) -> None:
        self._sdo_write(index, subindex, bytes([value & 0xFF]), wait_response)

    def sdo_write_u16(
        self,
        index: int,
        subindex: int,
        value: int,
        wait_response: bool = True,
    ) -> None:
        self._sdo_write(index, subindex, le_u16(value), wait_response)

    def sdo_write_i16(
        self,
        index: int,
        subindex: int,
        value: int,
        wait_response: bool = True,
    ) -> None:
        self._sdo_write(index, subindex, le_i16(value), wait_response)

    def sdo_write_u32(
        self,
        index: int,
        subindex: int,
        value: int,
        wait_response: bool = True,
    ) -> None:
        self._sdo_write(index, subindex, le_u32(value), wait_response)

    def sdo_write_i32(
        self,
        index: int,
        subindex: int,
        value: int,
        wait_response: bool = True,
    ) -> None:
        self._sdo_write(index, subindex, le_i32(value), wait_response)

    def sdo_read_u16(self, index: int, subindex: int) -> int:
        payload = self._sdo_read(index, subindex)
        return from_le_u16(payload)

    def sdo_read_i32(self, index: int, subindex: int) -> int:
        payload = self._sdo_read(index, subindex)
        return from_le_i32(payload)

    def _device_position(self, position: float) -> int:
        return int(round(position * self.config.position_factor))

    def _device_velocity(self, velocity: float) -> int:
        return int(round(velocity * self.config.velocity_factor))

    def _set_absolute_position_sdo(self, device_position: int, device_velocity: int) -> None:
        self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_ENABLE_OPERATION, wait_response=False)
        self.sdo_write_i8(self.MODE_OF_OPERATION, 0, self.MODE_POSITION, wait_response=False)
        self.sdo_write_i32(self.PROFILE_VELOCITY, 0, abs(device_velocity), wait_response=False)
        self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_ABSOLUTE_IMMEDIATE, wait_response=False)
        self.sdo_write_i32(self.TARGET_POSITION, 0, device_position, wait_response=False)

    def _set_relative_position_sdo(self, device_position: int, device_velocity: int) -> None:
        self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_ENABLE_OPERATION, wait_response=False)
        self.sdo_write_i8(self.MODE_OF_OPERATION, 0, self.MODE_POSITION, wait_response=False)
        self.sdo_write_i32(self.TARGET_POSITION, 0, device_position, wait_response=False)
        self.sdo_write_i32(self.PROFILE_VELOCITY, 0, abs(device_velocity), wait_response=False)
        self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_RELATIVE_PREPARE, wait_response=False)
        self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_RELATIVE_START, wait_response=False)

    def _set_velocity_sdo(self, device_velocity: int) -> None:
        self.sdo_write_i8(self.MODE_OF_OPERATION, 0, self.MODE_VELOCITY, wait_response=False)
        self.sdo_write_i32(self.TARGET_VELOCITY, 0, device_velocity, wait_response=False)
        self.sdo_write_u16(self.CONTROLWORD, 0, self.CONTROL_ENABLE_OPERATION, wait_response=False)

    def _ensure_position_pdo_armed(self) -> None:
        if self._position_pdo_armed:
            return
        self.sdo_write_i8(self.MODE_OF_OPERATION, 0, self.MODE_POSITION, wait_response=False)
        self.sdo_write_u16(
            self.CONTROLWORD,
            0,
            self.CONTROL_ABSOLUTE_IMMEDIATE,
            wait_response=False,
        )
        self._position_pdo_armed = True

    def _send_position_rpdo2(self, device_position: int, device_velocity: int) -> None:
        self._ensure_position_pdo_armed()
        data = le_i32(device_position) + le_i32(abs(device_velocity))
        self.bus.send(0x300 + self.node_id, data)

    def _send_velocity_rpdo3(self, device_velocity: int) -> None:
        data = le_u16(self.CONTROL_ENABLE_OPERATION)
        data += bytes([self.MODE_VELOCITY])
        data += le_i32(device_velocity)
        self.bus.send(0x400 + self.node_id, data)

    def _send_sync_position_rpdo4(self, device_position: int) -> None:
        self.bus.send(0x500 + self.node_id, le_i32(device_position))

    def _sdo_write(
        self,
        index: int,
        subindex: int,
        payload: bytes,
        wait_response: bool = True,
    ) -> None:
        if len(payload) == 1:
            command = 0x2F
            padded = payload + b"\x00\x00\x00"
        elif len(payload) == 2:
            command = 0x2B
            padded = payload + b"\x00\x00"
        elif len(payload) == 4:
            command = 0x23
            padded = payload
        else:
            raise ValueError("Only expedited 1/2/4 byte SDO writes are supported")

        data = bytes([command]) + le_u16(index) + bytes([subindex]) + padded
        if not wait_response:
            self.bus.send(0x600 + self.node_id, data)
            return

        for attempt in range(1, self.config.sdo_retry_attempts + 1):
            self.bus.send(0x600 + self.node_id, data)
            try:
                self._wait_sdo_response(index, subindex, expect_write_ack=True)
                return
            except TimeoutError:
                if attempt >= self.config.sdo_retry_attempts:
                    raise
                LOGGER.debug(
                    "Retrying SDO write node=%s index=0x%04X sub=0x%02X attempt=%d/%d",
                    self.node_id,
                    index,
                    subindex,
                    attempt + 1,
                    self.config.sdo_retry_attempts,
                )
                time.sleep(self.config.sdo_retry_delay_sec)

    def _sdo_read(self, index: int, subindex: int) -> bytes:
        data = bytes([0x40]) + le_u16(index) + bytes([subindex, 0x00, 0x00, 0x00, 0x00])
        for attempt in range(1, self.config.sdo_retry_attempts + 1):
            self.bus.send(0x600 + self.node_id, data)
            try:
                response = self._wait_sdo_response(index, subindex, expect_write_ack=False)
                return response[4:8]
            except TimeoutError:
                if attempt >= self.config.sdo_retry_attempts:
                    raise
                LOGGER.debug(
                    "Retrying SDO read node=%s index=0x%04X sub=0x%02X attempt=%d/%d",
                    self.node_id,
                    index,
                    subindex,
                    attempt + 1,
                    self.config.sdo_retry_attempts,
                )
                time.sleep(self.config.sdo_retry_delay_sec)

        raise TimeoutError(
            f"SDO read timeout node={self.node_id} index=0x{index:04X} sub=0x{subindex:02X}"
        )

    def _wait_sdo_response(
        self,
        index: int,
        subindex: int,
        expect_write_ack: bool,
    ) -> bytes:
        deadline = time.monotonic() + self.config.sdo_timeout_sec
        expected_id = 0x580 + self.node_id

        while time.monotonic() < deadline:
            msg = self.bus.recv(timeout=0.05)
            if msg is None:
                continue

            data = bytes(msg.data)
            if self.handle_message(msg.arbitration_id, data):
                continue

            if msg.arbitration_id != expected_id or len(data) < 8:
                continue
            if data[1:3] != le_u16(index) or data[3] != subindex:
                continue
            if data[0] == 0x80:
                abort_code = struct.unpack("<I", data[4:8])[0]
                raise SDOAbortError(
                    f"SDO abort node={self.node_id} index=0x{index:04X} "
                    f"sub=0x{subindex:02X} abort=0x{abort_code:08X}"
                )
            if expect_write_ack and data[0] == 0x60:
                return data
            if not expect_write_ack:
                return data

        action = "write" if expect_write_ack else "read"
        raise TimeoutError(
            f"SDO {action} timeout node={self.node_id} "
            f"index=0x{index:04X} sub=0x{subindex:02X}"
        )


def estimate_motion_timeout(delta_turns: float, rpm: float, settle_time: float = 3.0) -> float:
    if rpm <= 0:
        return 10.0
    turns_per_second = rpm / 60.0
    return abs(delta_turns) / turns_per_second + settle_time


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="57AIM30 absolute-position test controller")
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=1000000)
    parser.add_argument("--node-id", type=int, default=3)
    parser.add_argument("--rpm", type=float, default=80.0)
    parser.add_argument("--travel-mm", type=float, default=50.0)
    parser.add_argument("--pulses-per-rev", type=int, default=DEFAULT_PULSES_PER_REV)
    parser.add_argument("--wheel-diameter-mm", type=float, default=56)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    bus = CANBus(
        CANBusConfig(
            interface=args.interface,
            channel=args.channel,
            bitrate=args.bitrate,
        )
    )
    motor = CANopen402Motor(
        CANopen402Config(
            node_id=args.node_id,
            name=f"57AIM30 node {args.node_id}",
            pulses_per_rev=args.pulses_per_rev,
            wheel_diameter_mm=args.wheel_diameter_mm,
            mode_of_operation=CANopen402Motor.MODE_POSITION,
            target_transport="sdo",
            default_profile_velocity=args.rpm,
            absolute_position=True,
        ),
        bus,
    )

    try:
        print(f"Initializing 57AIM30 controller on node {args.node_id}...")
        motor.initialize()
        initial_pulses = motor.try_read_actual_position(
            "Read initial position",
            fallback_to_cache=False,
        )
        if initial_pulses is None:
            print("Initial position: unknown (SDO read timed out)")
        else:
            initial_turns = motor.pulses_to_turns(initial_pulses)
            initial_mm = motor.pulses_to_mm(initial_pulses)
            print(
                f"Initial position: {initial_pulses} pulses "
                f"({initial_turns:.4f} turns, {initial_mm:.3f} mm)"
            )

        test_positions_mm = (
            ("Move to center", 0.0),
            # ("Move right 10cm", args.travel_mm),
            ("Move left 10cm", args.travel_mm),
            # ("Move back to center", 0.0),
            # ("Move left 10cm", -args.travel_mm),
            # ("Move back to center", 0.0),
            # ("Move left 10cm", -args.travel_mm),
            # ("Move back to center", 0.0),
        )
        for label, target_mm in test_positions_mm:
            print(f"{label}: target={target_mm:.3f} mm")
            try:
                final_mm = motor.move_and_wait_position(target_mm, args.rpm)
            except TimeoutError as exc:
                LOGGER.warning("%s: move command timed out but controller will continue: %s", label, exc)
                final_mm = float("nan")

            final_pulses = motor.try_read_actual_position(
                f"{label} final position",
                fallback_to_cache=True,
            )
            final_turns = motor.pulses_to_turns(final_pulses) if final_pulses is not None else float("nan")
            final_pulses_text = str(final_pulses) if final_pulses is not None else "unknown"
            statusword = motor.try_read_statusword(
                f"{label} final statusword",
                fallback_to_cache=True,
            )
            statusword_text = f"0x{statusword:04X}" if statusword is not None else "unknown"
            print(
                f"{label}: final={final_mm:.3f} mm "
                f"({final_turns:.4f} turns, {final_pulses_text} pulses), "
                f"statusword={statusword_text}"
            )
    finally:
        try:
            motor.quick_stop()
        except Exception:
            LOGGER.exception("Quick stop failed")
        bus.shutdown()


if __name__ == "__main__":
    main()
