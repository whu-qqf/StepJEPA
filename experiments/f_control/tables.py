"""Regenerate the quantitative appendix from valid episodes. Ratios are pooled by tick."""

import csv
from collections import Counter
from statistics import mean, median
from summarize import OUT

episodes = list(csv.DictReader((OUT / "episodes.csv").open()))
assert len(episodes) == 4368
out = []
put = out.append


def select(s, a="E", g="shadow", d=None):
    return [
        x
        for x in episodes
        if x["scene"] == s
        and x["arm"] == a
        and x["guard"] == g
        and (x["delay_ms"] != "orin" if d is None else x["delay_ms"] == str(d))
    ]


def values(b, k):
    return [float(x[k]) for x in b if x[k]]


def total(b, k):
    return int(sum(values(b, k)))


def fmt(b, k, fn=mean, digits=3):
    v = values(b, k)
    return f"{fn(v):.{digits}f}" if v else "—"


def absmean(y):
    return mean(map(abs, y))


def counts(b, *terms):
    return [total(b, k) for k in terms]


def pct(b, k):
    return f"{100 * total(b, k) / total(b, 'ticks'):.3f}"


def line(*args):
    put("| " + " | ".join(map(str, args)) + " |")


def head(text):
    put("")
    line(*text.split())
    line(*["---"] * len(text.split()))


put("# 冻结评估数据表")
put("")
put(
    "表内组别均指控制链。固定档合并时每个延迟同权取样，超速百分比按实际有效子步汇总。距离、速度、角度、时间单位分别为 m、m/s、度、ms。"
)
put("")
put("## 固定延迟的路线对照")
put("")
put(
    "每行 40 回合。完成为进入目标圈。过末阶按躯干沿 x 达到首阶后 1.52 m 判定，不要求横向对准。超速指任一轴大于 10 rad/s。前 1 秒自下发前进指令算起。"
)
for g in ("shadow", "strict"):
    put("")
    put("### " + g)
    head(
        "场景 组 完成 过末阶 无超速完成 无保护完成 超速回合 超速步% 六轴超速步% 前1秒超速 锁零 硬故障 跌倒 前进速度 绝对横移 绝对偏航 MAE厘米"
    )
    for s in (
        "up120",
        "up110",
        "up130",
        "down120",
        "narrow_stepping_stones",
        "concentric_gaps",
    ):
        for a in "ABCDE":
            b = select(s, a, g)
            assert len(b) == 40
            line(
                s,
                a,
                total(b, "success"),
                total(b, "beyond_stairs") if s.startswith(("up", "down")) else "—",
                *counts(b, "safe_speed", "safe_guard", "speed"),
                pct(b, "speed_ticks"),
                pct(b, "six_ticks"),
                *counts(b, "early_speed", "latched", "hard", "fall"),
                fmt(b, "vx"),
                fmt(b, "y", absmean),
                fmt(b, "yaw_deg", absmean, 2),
                fmt(b, "mae_cm", mean, 2),
            )
put("")
put("## 1.20 m 上楼的首次事件")
put("")
put(
    "影子回放。时刻从仿真开始计，前进从 2000 ms 开始。高度与时刻取中位数，时间差按每个回合先作差再取中位数。负值表示首次超速早于触碰。限速列为首次超速膝的前 10 个积分区间中超过 90% 触发目标速率限制的回合数。"
)
head(
    "组 回复延迟 回合 触碰 撞高mm 触碰时刻 首超时刻 首超减触碰 首膝超减触碰 膝限速>90% 触碰早于膝超 首超右踝pitch 到达"
)
for a in "ABCDE":
    for d in [None, 0, 5, 10, 15, 20] + (["orin"] if a == "E" else []):
        b = select("up120", a, d=d)
        line(
            a,
            d if d is not None else "固定合并",
            len(b),
            len(values(b, "first_riser_ms")),
            *[
                fmt(b, k, median, 1)
                for k in (
                    "first_height_mm",
                    "first_riser_ms",
                    "first_speed_ms",
                    "speed_minus_hit_ms",
                    "knee_minus_hit_ms",
                )
            ],
            sum(v > 0.9 for v in values(b, "knee_rate_50ms")),
            sum(v > 0 for v in values(b, "knee_minus_hit_ms")),
            sum(x["first_joint"] == "right_ankle_pitch_joint" for x in b),
            total(b, "success"),
        )
put("")
put("## 平地固定延迟")
put("")
put(
    "每行每种口径各 20 回合。影子列的停距为停车后末位置减撤令时位置，残速为撤令 2 秒时机体前向速度绝对值。严格列的无保护跑满需同时满足时长、无跌倒、无任何保护。"
)
head(
    "场景 组 影子跑满 无保护跑满 超速回合 超速步% 峰值rad/s 前进速度 绝对横移 绝对偏航 停距 残速 严格锁零 严格无保护跑满 严格速度"
)
for s in dict.fromkeys(
    x["scene"] for x in episodes if x["scene"].startswith(("stand", "straight", "stop"))
):
    for a in "ABCDE":
        b = select(s, a)
        c = select(s, a, "strict")
        assert len(b) == len(c) == 20
        line(
            s,
            a,
            *counts(b, "success", "safe_guard", "speed"),
            pct(b, "speed_ticks"),
            fmt(b, "peak_rad_s", max, 2),
            fmt(b, "vx"),
            fmt(b, "y", absmean),
            fmt(b, "yaw_deg", absmean, 2),
            fmt(b, "stop_dx"),
            fmt(b, "stop_abs_v2"),
            *counts(c, "latched", "safe_guard"),
            fmt(c, "vx"),
        )
put("")
put("## E 组补充随机延迟")
put("")
put(
    "每组主延迟按回合抽一次，影子与严格共用相同的预生成请求延迟，终止时刻允许不同。实际计数在 orin.csv。"
)
head("场景 口径 回合 完成 无保护完成 超速回合 超速步% 锁零 实际延迟均值ms")
for s in dict.fromkeys(x["scene"] for x in episodes):
    for g in ("shadow", "strict"):
        b = select(s, "E", g, "orin")
        line(
            s,
            g,
            len(b),
            *counts(b, "success", "safe_guard", "speed"),
            pct(b, "speed_ticks"),
            total(b, "latched"),
            fmt(b, "delay"),
        )
(OUT / "tables.md").write_text("\n".join(out) + "\n")
print("episodes", len(episodes), "ticks", total(episodes, "ticks"))
print(
    "up120 strict E", Counter(x["first_guard"] for x in select("up120", "E", "strict"))
)
