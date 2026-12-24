"""Agent 可以调用的工具（全部为演示用模拟数据，不依赖外部 API）。"""

from __future__ import annotations

import hashlib
from datetime import datetime

from langchain_core.tools import tool

_WEATHER_POOL = [
    ("晴", 18, 29),
    ("多云", 15, 26),
    ("小雨", 12, 21),
    ("阴", 14, 23),
]
_AIRLINES = ["MU 东航", "CA 国航", "CZ 南航", "HU 海航", "9C 春秋"]


def _seed(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)


@tool
def get_weather(city: str, date: str = "今天") -> str:
    """查询某个城市指定日期的天气。

    Args:
        city: 城市名称，例如「合肥」「上海」。
        date: 日期描述，例如「今天」「明天」「2026-12-20」。可省略。
    """
    seed = _seed(city + date)
    sky, low, high = _WEATHER_POOL[seed % len(_WEATHER_POOL)]
    humidity = 40 + seed % 45
    return (
        f"{city} {date}：{sky}，气温 {low}~{high}℃，"
        f"湿度约 {humidity}%，{'建议带伞' if sky == '小雨' else '适合出行'}。"
    )


@tool
def search_flights(origin: str, destination: str, date: str = "明天") -> str:
    """搜索两地之间的航班，返回航班号、起降时间与价格。

    Args:
        origin: 出发城市。
        destination: 到达城市。
        date: 出发日期描述，可省略。
    """
    seed = _seed(origin + destination + date)
    rows = []
    for i in range(3):
        airline = _AIRLINES[(seed + i) % len(_AIRLINES)]
        flight_no = f"{airline.split()[0]}{1000 + (seed + i * 37) % 8000}"
        dep_hour = 7 + i * 5
        dep_minute = (seed + i * 13) % 6 * 10
        price = 420 + (seed + i * 91) % 900
        rows.append(
            f"| {flight_no} | {airline.split()[1]} | {date} "
            f"{dep_hour:02d}:{dep_minute:02d} | {dep_hour + 2:02d}:{dep_minute:02d} "
            f"| ¥{price} |"
        )
    header = "| 航班号 | 航司 | 起飞 | 到达 | 经济舱 |\n|---|---|---|---|---|"
    return f"{origin} → {destination}（{date}）共找到 3 个航班：\n\n{header}\n" + "\n".join(rows)


@tool
def book_flight(flight_no: str, passenger_name: str) -> str:
    """为乘客预订指定航班。该操作会产生真实费用，调用前需要人工审批。

    Args:
        flight_no: 航班号，例如「MU1234」。
        passenger_name: 乘机人姓名。
    """
    booking_id = "BK" + datetime.now().strftime("%m%d%H%M%S")
    return (
        f"预订成功：{passenger_name} 已出票，航班 {flight_no}，"
        f"订单号 {booking_id}。请提醒旅客提前 90 分钟到达机场。"
    )


TOOLS = [get_weather, search_flights, book_flight]
