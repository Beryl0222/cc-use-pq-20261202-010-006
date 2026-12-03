"""人工确认区间对同一条候选路径的联合监督。

同一观测（航次）里的多条确认必须由同一条路径同时支持，因此本模块在原有
路径族之外，维护一个按“已命中第几条区间”分状态的前向/后向动态规划，
得到联合路径权重、联合自由能差以及对左侧（模板）特征的梯度。弱证据按
强度部分参与，登记问题（重复、重叠、不可达、联合冲突）只做诊断与隔离，
不让同一航次因多写同义区间而增加总权重。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .calibration import Prepared, prepare
from .alignment import prepared_align
from .contracts import Settings, exact_keys, integer, name, real, require
from .corridor import Corridor, Span, corridor
from .cost import FeatureAdjoint, LocalCosts
from .events import crossing_probability
from .messages import NO_PATH

MAX_CONFIRMATIONS = 8

# 诊断状态：applied 命中并参与；unreachable 真正不可达；ambiguous 有歧义暂不应用。
APPLIED, UNREACHABLE, AMBIGUOUS = "applied", "unreachable", "ambiguous"


@dataclass(frozen=True, slots=True)
class Confirmation:
    label: str
    start_row: int
    stop_row: int
    low: float
    high: float
    strength: float = 1.0

    @classmethod
    def from_json(cls, raw: object) -> "Confirmation":
        data = exact_keys(raw, {"label", "start_row", "stop_row", "low", "high"}, {"strength"})
        begin = integer(data["start_row"], "确认开始行", 0, 99_999)
        end = integer(data["stop_row"], "确认结束行", begin + 1, 100_000)
        low = real(data["low"], "确认区间下限", -1e8, 1e8)
        high = real(data["high"], "确认区间上限", low, 1e8)
        strength = real(data.get("strength", 1.0), "确认强度", 1e-8, 1.0)
        return cls(name(data["label"], "确认名称"), begin, end, low, high, strength)

    def to_json(self) -> dict:
        return {"label": self.label, "start_row": self.start_row, "stop_row": self.stop_row,
                "low": self.low, "high": self.high, "strength": self.strength}

    @property
    def strong(self) -> bool:
        # 强度 1 为硬确认，必须由同一条路径支持；小于 1 为弱证据。
        return self.strength == 1.0

    def signature(self) -> tuple:
        return (self.start_row, self.stop_row, self.low, self.high)

    def cells(self, at: Span, axis: np.ndarray) -> np.ndarray:
        if not self.start_row <= at.row < self.stop_row:
            return np.zeros(at.width, dtype=bool)
        right = axis[at.columns]
        return (right >= self.low) & (right <= self.high)


@dataclass(frozen=True, slots=True)
class WindowOutcome:
    label: str
    strength: float
    kind: str
    status: str
    reason: str | None
    hit_probability: float | None
    corridor_points: int
    supported_points: int

    def report(self) -> dict:
        return {"label": self.label, "strength": self.strength, "kind": self.kind,
                "status": self.status, "reason": self.reason,
                "hit_probability": self.hit_probability,
                "corridor_points": self.corridor_points,
                "supported_points": self.supported_points}


@dataclass(slots=True, eq=False)
class SupervisionPlan:
    station: str
    status: str
    reason: str | None
    applied: tuple[Confirmation, ...]
    reduction: "JointReduction | None"
    joint_hit_probability: float | None
    kappa: float
    windows: tuple[WindowOutcome, ...]

    def report(self) -> dict:
        return {
            "station": self.station, "status": self.status, "reason": self.reason,
            "applied": [item.label for item in self.applied],
            "mean_strength": self.kappa,
            "joint_hit_probability": self.joint_hit_probability,
            "confirmations": [item.report() for item in self.windows],
        }


class JointReduction:
    """按有序、行带互不相交的确认区间做联合路径归约。

    前向状态 w 表示路径到此格已依次命中前 w 条区间；末行状态 K 的配分即
    “同时命中全部区间”的路径族配分。后向状态 r 表示此后还需命中第 r 条
    及以后的区间。格点联合占用概率由两侧消息相加得到。
    """

    def __init__(self, band: Corridor, windows: tuple[Confirmation, ...], settings: Settings,
                 right_metres: np.ndarray) -> None:
        require(1 <= len(windows) <= MAX_CONFIRMATIONS, "联合确认数量不合法")
        ordered = sorted(windows, key=lambda item: (item.start_row, item.stop_row))
        for earlier, later in zip(ordered, ordered[1:]):
            require(earlier.stop_row <= later.start_row, "联合确认的行带相交，无法按序归约")
        self.band = band
        self.windows = ordered
        self.settings = settings
        self.states = len(ordered) + 1
        self.touches = np.zeros((band.cells, len(ordered)), dtype=bool)
        for span in band:
            for w, window in enumerate(ordered):
                self.touches[span.bucket, w] = window.cells(span, right_metres)
        # 行带 disjoint 是归约正确性的前提。
        require(not np.any(self.touches.sum(axis=1) > 1), "联合确认的行带相交，无法按序归约")

    def _forward(self, costs: LocalCosts) -> np.ndarray:
        band, cfg = self.band, self.settings
        up = cfg.step_left / cfg.temperature
        across = cfg.step_right / cfg.temperature
        table = np.full((band.cells, self.states), NO_PATH)
        previous: np.ndarray | None = None
        for span in band:
            scores = -costs.row(span).values / cfg.temperature
            width = span.width
            current = np.full((width, self.states), NO_PATH)
            touch = self.touches[span.bucket]
            touch_index = np.full(width, -1, dtype=np.int64)
            if touch.size:
                hit = np.nonzero(touch.any(axis=1))[0]
                touch_index[hit] = np.nonzero(touch[hit])[1]
            for k in range(width):
                column = span.start + k
                if not np.isfinite(scores[k]):
                    continue
                if span.row == 0 and column == 0:
                    state = 1 if touch_index[k] == 0 else 0
                    current[k, state] = scores[k]
                    continue
                incoming = np.full(self.states, NO_PATH)
                if previous is not None:
                    diagonal = previous.at(column - 1)
                    above = previous.at(column) - up
                    incoming = np.logaddexp(diagonal, above)
                if k:
                    incoming = np.logaddexp(incoming, current[k - 1] - across)
                emission = scores[k]
                t = touch_index[k]
                if t < 0:
                    current[k] = emission + incoming
                else:
                    # 未命中第 t 条的路径保留原状态；命中的状态 t 并入 t+1。
                    current[k] = emission + incoming
                    current[k, t] = NO_PATH
                    current[k, t + 1] = emission + np.logaddexp(incoming[t], incoming[t + 1])
            table[span.bucket] = current
            previous = _SpanRow(span.start, current)
        return table

    def evaluate(self, costs: LocalCosts, derivative: bool) -> "JointOutcome":
        band, cfg = self.band, self.settings
        table = self._forward(costs)
        final = band.right_count - 1
        end_span = band.span(band.left_count - 1)
        end_k = final - end_span.start
        ending = table[end_span.bucket][end_k]
        logz_joint = ending[-1]
        if logz_joint == NO_PATH:
            return JointOutcome(NO_PATH, None, None)
        up = cfg.step_left / cfg.temperature
        across = cfg.step_right / cfg.temperature
        adjoint = FeatureAdjoint(costs) if derivative else None
        joint_mass = np.zeros(band.cells)
        # 后向状态 r 表示进入本格后仍需命中第 r..K-1 条区间；消息含本格发射。
        # 状态 K（无剩余区间）即普通无约束后缀，状态 r<K 只在窗口行带上有定义。
        next_row: np.ndarray | None = None
        for i in range(band.left_count - 1, -1, -1):
            span = band.span(i)
            cell = costs.row(span, derivative=derivative)
            scores = cell.values / -cfg.temperature
            width = span.width
            backward = np.full((width, self.states), NO_PATH)
            touch = self.touches[span.bucket]
            touch_index = np.full(width, -1, dtype=np.int64)
            if touch.size:
                hit = np.nonzero(touch.any(axis=1))[0]
                touch_index[hit] = np.nonzero(touch[hit])[1]
            forward_here = table[span.bucket]
            for k in range(width - 1, -1, -1):
                column = span.start + k
                if not np.isfinite(scores[k]):
                    continue
                successor = np.full(self.states, NO_PATH)
                if next_row is not None:
                    successor = np.logaddexp(successor, next_row.at(column + 1))
                    successor = np.logaddexp(successor, next_row.at(column) - up)
                if k + 1 < width:
                    successor = np.logaddexp(successor, backward[k + 1] - across)
                t = touch_index[k]
                if span.row == band.left_count - 1 and column == final:
                    # 终点无后缀：状态 K 恒可行；若终点格本身命中第 t 条，则状态 t 也可行。
                    successor = np.full(self.states, NO_PATH)
                    successor[self.states - 1] = 0.0
                    terminal_touch = t
                else:
                    terminal_touch = -1
                if t < 0:
                    backward[k] = scores[k] + successor
                else:
                    # 本格命中第 t 条：进入状态 r=t 的需求在此满足，与状态 r=t+1
                    # 一样接续“无第 t 条约束”的后缀 successor[t+1]；其余状态不变。
                    backward[k] = scores[k] + successor
                    backward[k, t] = scores[k] + successor[t + 1]
                    backward[k, t + 1] = scores[k] + successor[t + 1]
                if terminal_touch >= 0:
                    backward[k, terminal_touch] = scores[k]
            # backward 含本格发射，组合时扣除一次，避免同格发射重复计入。
            # 两侧任一状态不可达时该项为 -inf，先屏蔽再取指数，避免 inf-inf 产生 NaN。
            valid_pair = np.isfinite(forward_here) & np.isfinite(backward)
            probabilities = np.zeros(width)
            if valid_pair.any():
                score_column = np.repeat(scores[:, None], self.states, axis=1)
                log_weight = np.full(valid_pair.shape, NO_PATH)
                log_weight[valid_pair] = (
                    forward_here[valid_pair] + backward[valid_pair]
                    - score_column[valid_pair] - logz_joint)
                probabilities = np.where(valid_pair, np.exp(np.minimum(0.0, log_weight)), 0.0).sum(axis=1)
            joint_mass[span.bucket] = probabilities
            if adjoint is not None:
                assert cell.derivative is not None
                adjoint.add(span, probabilities, cell.derivative)
            next_row = _SpanRow(span.start, backward)
        left_gradient = None
        if adjoint is not None:
            left_gradient, _ = adjoint.finish()
        return JointOutcome(logz_joint, joint_mass, left_gradient)


@dataclass(slots=True, eq=False)
class _SpanRow:
    start: int
    values: np.ndarray

    def at(self, column: int) -> np.ndarray:
        j = column - self.start
        if 0 <= j < len(self.values):
            return self.values[j]
        return np.full(self.values.shape[1], NO_PATH)


@dataclass(slots=True, eq=False)
class JointOutcome:
    logz: float
    probability: np.ndarray | None
    left_gradient: np.ndarray | None


def _registry(items: tuple[Confirmation, ...]) -> tuple[list[Confirmation], list[Confirmation], list[Confirmation]]:
    """拆分完全重复登记、行带重叠登记与可进入联合归约的唯一区间。"""
    unique: list[Confirmation] = []
    duplicates: list[Confirmation] = []
    seen: dict[tuple, Confirmation] = {}
    for item in items:
        if item.signature() in seen:
            duplicates.append(item)
        else:
            seen[item.signature()] = item
            unique.append(item)
    ordered = sorted(unique, key=lambda item: (item.start_row, item.stop_row))
    disjoint: list[Confirmation] = []
    overlaps: list[Confirmation] = []
    for item in ordered:
        if disjoint and item.start_row < disjoint[-1].stop_row:
            overlaps.append(item)
        else:
            disjoint.append(item)
    return disjoint, duplicates, overlaps


def plan_supervision(station: str, confirmations: tuple[Confirmation, ...], left: Prepared,
                     right: Prepared, settings: Settings) -> SupervisionPlan:
    """对一次观测的全部人工确认做可行性诊断，并给出可应用的联合监督。"""
    require(1 <= len(confirmations) <= MAX_CONFIRMATIONS, "单次观测的确认区间数量不合法")
    labels = [item.label for item in confirmations]
    require(len(set(labels)) == len(labels), "同一观测的确认区间名称重复")
    for item in confirmations:
        require(item.stop_row <= left.source.count, "确认区间行号超出前期观测")
    if not confirmations:
        return SupervisionPlan(station, "empty", None, (), None, None, 0.0, ())
    cfg = replace(settings, posterior=False, gradient=False, viterbi=False)
    band = corridor(left.source, right.source, cfg)
    disjoint, duplicates, overlaps = _registry(confirmations)
    outcomes: dict[str, WindowOutcome] = {}
    for item in duplicates:
        outcomes[item.label] = WindowOutcome(
            item.label, item.strength, "strong" if item.strong else "weak",
            AMBIGUOUS, "duplicate-range", None, 0, 0)
    for item in overlaps:
        outcomes[item.label] = WindowOutcome(
            item.label, item.strength, "strong" if item.strong else "weak",
            AMBIGUOUS, "overlapping-range", None, 0, 0)
    if not disjoint:
        return SupervisionPlan(station, AMBIGUOUS, "all-registrations-ambiguous", (), None, None, 0.0,
                               tuple(outcomes[label] for label in (item.label for item in confirmations)))
    # 单区间核对复用既有两态穿越概率，得到各自是否真正可达。
    singles = {row["label"]: row for row in
               crossing_probability(left.source, right.source, left.calibration, cfg, tuple(disjoint))}
    reachable: list[Confirmation] = []
    for item in disjoint:
        stat = singles[item.label]
        kind = "strong" if item.strong else "weak"
        if stat["corridor_points"] == 0:
            reason = "outside-corridor"
        elif stat["supported_points"] == 0 or stat["log_partition"] is None:
            reason = "no-supported-cell"
        elif stat["hit_probability"] == 0.0:
            reason = "missing-route"
        else:
            reason = None
        if reason is None:
            reachable.append(item)
            outcomes[item.label] = WindowOutcome(
                item.label, item.strength, kind, APPLIED, None,
                stat["hit_probability"], stat["corridor_points"], stat["supported_points"])
        else:
            outcomes[item.label] = WindowOutcome(
                item.label, item.strength, kind, UNREACHABLE, reason,
                stat["hit_probability"], stat["corridor_points"], stat["supported_points"])
    if not reachable:
        return SupervisionPlan(station, UNREACHABLE, "all-confirmations-unreachable", (), None, None, 0.0,
                               tuple(outcomes[item.label] for item in confirmations))
    costs = LocalCosts(left, right, cfg)
    strong = [item for item in reachable if item.strong]
    weak = [item for item in reachable if not item.strong]

    def joint_logz(chosen: list[Confirmation]) -> float:
        reduction = JointReduction(band, tuple(chosen), cfg, right.source.metres)
        return reduction.evaluate(costs, False).logz

    if strong and joint_logz(strong) == NO_PATH:
        # 硬确认本身不可能同时成立：监督部分整体标记冲突，对齐证据仍可继续训练。
        for item in strong:
            record = outcomes[item.label]
            outcomes[item.label] = WindowOutcome(record.label, record.strength, record.kind,
                                                 AMBIGUOUS, "joint-conflict", record.hit_probability,
                                                 record.corridor_points, record.supported_points)
        for item in weak:
            record = outcomes[item.label]
            outcomes[item.label] = WindowOutcome(record.label, record.strength, record.kind,
                                                 AMBIGUOUS, "joint-conflict", record.hit_probability,
                                                 record.corridor_points, record.supported_points)
        return SupervisionPlan(station, "conflict", "strong-confirmations-incompatible", (), None,
                               None, 0.0, tuple(outcomes[item.label] for item in confirmations))
    chosen = list(strong)
    # 弱证据逐条贪心：能与已选区间由同一条路径支持才部分影响学习，否则隔离并解释。
    for item in weak:
        trial = [*chosen, item]
        if joint_logz(trial) == NO_PATH:
            record = outcomes[item.label]
            outcomes[item.label] = WindowOutcome(record.label, record.strength, record.kind,
                                                 AMBIGUOUS, "joint-conflict", record.hit_probability,
                                                 record.corridor_points, record.supported_points)
        else:
            chosen = trial
    if not chosen:
        return SupervisionPlan(station, "conflict", "no-joint-supervision", (), None, None, 0.0,
                               tuple(outcomes[item.label] for item in confirmations))
    reduction = JointReduction(band, tuple(chosen), cfg, right.source.metres)
    joint = reduction.evaluate(costs, False)
    require(joint.logz != NO_PATH, "联合监督路径意外不可达")
    full_logz = _full_log_partition(band, costs, cfg)
    hit = float(np.exp(min(0.0, joint.logz - full_logz)))
    kappa = float(np.mean([item.strength for item in chosen]))
    return SupervisionPlan(station, APPLIED, None, tuple(chosen), reduction, hit, kappa,
                           tuple(outcomes[item.label] for item in confirmations))


def _full_log_partition(band: Corridor, costs: LocalCosts, cfg: Settings) -> float:
    """不带任何区间约束的完整路径对数配分，用于把联合配分换算成命中概率。"""
    from .messages import forward

    previous = None
    for span in band:
        energy = -costs.row(span).values / cfg.temperature
        previous, _ = forward(span, energy, previous, cfg)
    assert previous is not None
    value = previous.at(band.right_count - 1)
    require(value != NO_PATH, "可达观测缺少完整路径配分")
    return float(value)


def diagnose_examples(anchor: Prepared, examples: tuple, settings: Settings) -> list[SupervisionPlan]:
    """对训练合同中每条带人工确认的样带输出可行性诊断（不改动任何样本权重）。"""
    reports: list[SupervisionPlan] = []
    for example in examples:
        if not example.confirmations:
            continue
        sample = prepare(example.scan, anchor.calibration)
        reachable = prepared_align(anchor, sample, replace(settings, shift=example.shift))
        if reachable.status != "aligned":
            windows = tuple(WindowOutcome(
                item.label, item.strength, "strong" if item.strong else "weak",
                UNREACHABLE, "alignment-unreachable", None, 0, 0)
                for item in example.confirmations)
            reports.append(SupervisionPlan(example.scan.station, UNREACHABLE,
                                           reachable.reason or "unreachable", (), None, None, 0.0, windows))
            continue
        reports.append(plan_supervision(
            example.scan.station, example.confirmations, anchor, sample,
            replace(settings, shift=example.shift)))
    return reports
