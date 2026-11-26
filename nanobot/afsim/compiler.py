"""AFSIM 想定编译器（AFSIM Scenario Compiler）— ScenarioIR → AFSIM 文本。"""

from __future__ import annotations

from math import log10
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .capabilities import (
    DEFAULT_CAPABILITY_REGISTRY,
    CapabilityKind,
    CapabilityRegistry,
)
from .schemas import GeoPoint, PlatformIR, RoutePointIR, ScenarioIR, ScheduledEngagementIR, SensorIR


class CompileError(ValueError):
    """Raised when a valid ScenarioIR cannot be compiled by the MVP backend."""


def _number(value: float) -> str:
    return f"{value:.8f}".rstrip("0").rstrip(".") or "0"


def _dms(value: float, positive: str, negative: str) -> str:
    """把十进制度转成 AFSIM 的 ``d:m:s`` 坐标词元。

    必须用 d:m:s 而不是十进制度。证据有两条且互相印证:

    - ``afsim-refs/errors-ref.md`` 的 E005 ``Invalid position format`` 把
      ``position 30.0N 120.0E`` 明确列为错误写法, 根因写的是"AFSIM 要求 d:m:s N/S e/w";
    - 真实可运行语料 (afsim_project) 里 189 行 position 全是 d:m:s, 十进制度 0 行。

    早先版本直接输出 ``30n 120e``, 也就是被文档点名的那种错误形式 —— 静态检查全绿,
    但真机大概率在解析阶段就报 E005。
    """
    hemisphere = positive if value >= 0 else negative
    total = abs(value)
    degrees = int(total)
    minutes_full = (total - degrees) * 60.0
    minutes = int(minutes_full)
    seconds = (minutes_full - minutes) * 60.0

    # 浮点误差可能把秒推到 60, 需要向上进位, 否则会写出 30:00:60n 这种非法值
    if round(seconds, 3) >= 60.0:
        seconds = 0.0
        minutes += 1
    if minutes >= 60:
        minutes -= 60
        degrees += 1

    seconds_text = f"{seconds:06.3f}".rstrip("0").rstrip(".")
    return f"{degrees}:{minutes:02d}:{seconds_text}{hemisphere}"


def _latitude(value: float) -> str:
    return _dms(value, "n", "s")


def _longitude(value: float) -> str:
    return _dms(value, "e", "w")


def _position(point: GeoPoint) -> str:
    return (
        f"{_latitude(point.latitude_deg)} {_longitude(point.longitude_deg)} "
        f"altitude {_number(point.altitude_m)} m"
    )


def _route_position(point: RoutePointIR) -> str:
    value = _position(point.position)
    if point.heading_deg is not None:
        value += f" heading {_number(point.heading_deg)} deg"
    if point.speed_mps is not None:
        value += f" speed {_number(point.speed_mps)} m/s"
    return value


def _route_points(platform: PlatformIR) -> list[RoutePointIR]:
    """返回真正写进 AFSIM 的航路点列表。

    AFSIM 的行为 (2.9.0 实测, 官方 demo ``2v2_air_movers.txt`` 也是同一写法):
    平台一旦带 ``route``, mover 就从**第一个航路点**出发, 平台级 ``position`` 只是
    等价于第一航路点、不会额外插在航路之前。也就是说::

        platform p TYPE
           position A          # 实际被忽略
           route
              position B       # 平台从这里起飞
           end_route

    而 IR 的语义是 ``position`` = 初始位置。若不补一个航路点, 生成的想定会让飞机
    直接出现在第一个航路点, 丢掉从初始位置到该点的进场航段 (12v12 场景里表现为
    双方 240 km 对头进场变成相邻起飞、几何全错)。

    这里在航路不从初始位置开始时, 把初始位置作为 0 号航路点补上。速度沿用首段,
    航向用平台初始航向, 保证第一段有确定的运动参数。
    """
    if not platform.route:
        return []
    first = platform.route[0]
    same_spot = (
        abs(first.position.latitude_deg - platform.position.latitude_deg) < 1e-6
        and abs(first.position.longitude_deg - platform.position.longitude_deg) < 1e-6
        and abs(first.position.altitude_m - platform.position.altitude_m) < 1e-3
    )
    if same_spot:
        return list(platform.route)
    start = RoutePointIR(
        position=platform.position,
        speed_mps=first.speed_mps,
        heading_deg=platform.heading_deg,
    )
    return [start, *platform.route]


def _platform_type_key(platform: PlatformIR) -> str:
    """统一两种输出的类型名；IR 型号是标签，不是已加载的 AFSIM 父类型。"""
    if platform.mover_type:
        suffix = platform.mover_type.removeprefix("WSF_").removesuffix("_MOVER")
        return f"{platform.platform_type}_{suffix}"
    if platform.platform_type.startswith("WSF_"):
        return f"{platform.platform_type}_STATIC"
    return platform.platform_type


def _fire_script(engagement: ScheduledEngagementIR) -> str:
    """定时开火脚本；目标已被删除时跳过，不向 MakeTrack/Fire 传空引用。

    即时效应武器命中后目标平台会被移出仿真。多个射手攻击同一目标时, 后执行的
    ``FindPlatform`` 返回空引用, 直接链式调用 ``MakeTrack()`` 会触发 Script Exception。
    判空写法与真实语料 ``prdata/rules_utils.txt`` 中的
    ``WsfPlatform target_plat = WsfSimulation.FindPlatform(...)`` / ``IsValid()`` 一致。
    """
    return "\n".join([
        f"   execute at_time {_number(engagement.fire_time_s)} sec absolute",
        f'      WsfPlatform target_plat = WsfSimulation.FindPlatform("{engagement.target_platform}");',
        "      if (target_plat.IsValid())",
        "      {",
        f'         Weapon("{engagement.weapon_name}").Fire(target_plat.MakeTrack());',
        "      }",
        "   end_execute",
    ])


def _sensor_definition(sensor: SensorIR) -> str:
    """Shared single-file/project sensor rendering, with explicit RF dependencies."""
    lines: list[str] = []
    rf = sensor.radar
    if rf is not None:
        for suffix, gain in (("TX_GAIN", rf.tx_antenna_gain_db), ("RX_GAIN", rf.rx_antenna_gain_db)):
            lines += [
                f"antenna_pattern {sensor.sensor_type_id}_{suffix}",
                "   uniform_pattern",
                f"      peak_gain {_number(gain)} dB",
                "      azimuth_beamwidth 360 deg",
                "      elevation_beamwidth 180 deg",
                "end_antenna_pattern",
                "",
            ]
    lines += [f"sensor {sensor.sensor_type_id} {sensor.base_type}", "   mode_template",
              f"      frame_time {_number(sensor.frame_time_s)} sec"]
    if sensor.reports_location:
        lines.append("      reports_location")
    if rf is not None:
        lines += [
            "      transmitter",
            f"         frequency {rf.frequency_hz:.12g} hz",
            f"         power {rf.power_w:.12g} watts",
            f"         antenna_pattern {sensor.sensor_type_id}_TX_GAIN",
            "      end_transmitter",
            "      receiver",
            f"         antenna_pattern {sensor.sensor_type_id}_RX_GAIN",
            # Fixed-point _number would round tiny SI noise powers to zero.
            f"         noise_power {_number(10 * log10(rf.noise_power_w))} dbw",
            "      end_receiver",
        ]
    lines += ["   end_mode_template", f"   mode {sensor.mode_name}",
              f"      maximum_range {_number(sensor.maximum_range_m)} m", "   end_mode"]
    if sensor.ignore_same_side:
        lines.append("   ignore_same_side")
    lines += ["end_sensor", ""]
    return "\n".join(lines)


def _platform_types(scenario: ScenarioIR) -> dict[str, tuple[str, str | None]]:
    """按型号和 mover 去重，并拒绝不同配置映射到同一个类型名。"""
    types: dict[str, tuple[str, str | None]] = {}
    for platform in scenario.platforms:
        key = _platform_type_key(platform)
        spec = (platform.platform_type, platform.mover_type)
        if key in types and types[key] != spec:
            raise CompileError(f"platform type name collision: {key}")
        types[key] = spec
    return types


class AfsimCompiler:
    """AFSIM 想定编译器：编译经过校验的 ScenarioIR MVP 子集。"""

    def __init__(
        self,
        template_dir: Path | None = None,
        capability_registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
    ) -> None:
        templates = template_dir or Path(__file__).with_name("templates")
        self._environment = Environment(
            loader=FileSystemLoader(templates),
            undefined=StrictUndefined,
            autoescape=False,
            keep_trailing_newline=True,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._environment.filters.update(
            number=_number,
            position=_position,
            route_position=_route_position,
            route_points=_route_points,
            platform_type_key=_platform_type_key,
            fire_script=_fire_script,
            sensor_definition=_sensor_definition,
        )
        self._capability_registry = capability_registry

    def compile(self, scenario: ScenarioIR) -> str:
        if not scenario.sensors:
            raise CompileError("ScenarioIR.sensors must contain at least one sensor")
        if not scenario.platforms:
            raise CompileError("ScenarioIR.platforms must contain at least one platform")
        unsupported = sorted({
            sensor.base_type
            for sensor in scenario.sensors
            if not self._capability_registry.is_compiler_enabled(
                CapabilityKind.SENSOR_TYPE, sensor.base_type
            )
        })
        if unsupported:
            raise CompileError(f"unsupported MVP sensor base types: {unsupported}")
        unsupported_movers = sorted({
            platform.mover_type
            for platform in scenario.platforms
            if platform.mover_type is not None
            and not self._capability_registry.is_compiler_enabled(
                CapabilityKind.MOVER_TYPE, platform.mover_type
            )
        })
        if unsupported_movers:
            raise CompileError(f"unsupported MVP mover types: {unsupported_movers}")
        unsupported_weapons = sorted({
            weapon.weapon_type
            for platform in scenario.platforms
            for weapon in platform.weapons
            if not self._capability_registry.is_compiler_enabled(
                CapabilityKind.WEAPON_TYPE, weapon.weapon_type
            )
        })
        if unsupported_weapons:
            raise CompileError(f"unsupported MVP weapon types: {unsupported_weapons}")
        required_events = {
            "SENSOR_DETECTION_ATTEMPT",
            "SENSOR_TRACK_INITIATED",
            "EVENT_PIPE_REPLAY",
            "WEAPON_FIRED",
        }
        unsupported_events = sorted(
            event
            for event in required_events
            if not self._capability_registry.is_compiler_enabled(
                CapabilityKind.EVENT_TYPE, event
            )
        )
        if unsupported_events:
            raise CompileError(f"unsupported MVP event types: {unsupported_events}")
        template = self._environment.get_template("minimal_scenario.txt.j2")
        # 预计算唯一的 (platform_type, mover_type) 对, 让模板在实例化之前先声明类型。
        # 否则 linter 会报 "unknown platform type KJ500" (单文件模板之前靠默认值
        # WSF_PLATFORM 蒙混过关, 归一化层把默认值替换成具体类型后这个潜伏的 bug 就露出来了)。
        unique_types = [
            (key, mover) for key, (_, mover) in _platform_types(scenario).items()
        ]
        return template.render(
            scenario=scenario,
            unique_types=unique_types,
            has_weapons=any(platform.weapons for platform in scenario.platforms),
        )


def compile_scenario(scenario: ScenarioIR) -> str:
    return AfsimCompiler().compile(scenario)
