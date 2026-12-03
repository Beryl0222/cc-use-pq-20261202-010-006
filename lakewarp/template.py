"""综合多个可达观测的梯度，拟合一条可重用的模板样带。"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from math import fsum

import numpy as np

from .alignment import prepared_align
from .calibration import Calibration, Prepared, prepare
from .contracts import Settings, Transect, WorkspaceLimit, exact_keys, immutable, integer, real, require
from .cost import LocalCosts
from .supervision import Confirmation, SupervisionPlan, plan_supervision


@dataclass(frozen=True, slots=True)
class FitOptions:
    iterations: int = 12
    backtracks: int = 8
    initial_rate: float = 0.35
    tolerance: float = 1e-7
    ridge: float = 0.03
    smoothness: float = 0.05
    max_change: float = 3.0
    minimum: int = 1
    strict: bool = False
    confirmation_scale: float = 1.0

    def __post_init__(self) -> None:
        ints = {"iterations": (1, 100), "backtracks": (0, 25), "minimum": (1, 512)}
        for field_, bounds in ints.items():
            object.__setattr__(self, field_, integer(getattr(self, field_), field_, *bounds))
        rates = {"initial_rate": (1e-8, 10), "tolerance": (1e-12, 1),
                 "ridge": (0, 1e6), "smoothness": (0, 1e6), "max_change": (1e-6, 1e6),
                 "confirmation_scale": (0.0, 1e6)}
        for field_, bounds in rates.items():
            object.__setattr__(self, field_, real(getattr(self, field_), field_, *bounds))
        require(isinstance(self.strict, bool), "strict 须为布尔值")

    @classmethod
    def from_json(cls, raw: object) -> FitOptions:
        return cls(**exact_keys(raw, set(), set(cls.__dataclass_fields__)))


@dataclass(frozen=True, slots=True, eq=False)
class Example:
    scan: Transect
    weight: float = 1.0
    shift: float = 0
    confirmations: tuple[Confirmation, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        require(isinstance(self.scan, Transect), "拟合样本须为观测")
        object.__setattr__(self, "weight", real(self.weight, "训练权重", 1e-8, 1e6))
        object.__setattr__(self, "shift", real(self.shift, "训练位移", -2e8, 2e8))
        require(isinstance(self.confirmations, tuple), "人工确认须为列表")
        require(all(isinstance(item, Confirmation) for item in self.confirmations),
                "人工确认区间格式不符")
        labels = [item.label for item in self.confirmations]
        require(len(labels) <= 8 and len(set(labels)) == len(labels),
                "人工确认数量不合法或名称重复")
        for item in self.confirmations:
            require(item.stop_row <= self.scan.count, "人工确认行号超出观测")


@dataclass(frozen=True, slots=True)
class Iteration:
    number: int
    loss: float
    gradient_norm: float
    rate: float
    attempts: int


@dataclass(frozen=True, slots=True, eq=False)
class FitResult:
    profile: Transect
    examples: tuple[str, ...]
    excluded: dict[str, str]
    history: tuple[Iteration, ...]
    stop: str
    supervision: tuple[SupervisionPlan, ...] = ()


@dataclass(slots=True)
class Objective:
    value: float
    derivative: np.ndarray | None


def _profile(template: Transect, features: np.ndarray) -> Transect:
    return Transect(template.station, template.channels, template.metres, features, template.valid)


class FitContext:
    def __init__(self, anchor: Transect, examples: tuple[Example, ...], calibration: Calibration,
                 settings: Settings, learning: FitOptions) -> None:
        self.anchor = anchor
        self.settings = replace(settings, posterior=False, gradient=False, viterbi=False)
        self.learning = learning
        self.calibration = calibration
        indices = np.array([calibration.channels.index(ch) for ch in anchor.channels])
        self.scales = calibration.scale[indices]
        self.movable = anchor.valid & (calibration.weight[indices] > 0)
        radius = learning.max_change * self.scales
        self.low = np.maximum(-1e6, anchor.features - radius)
        self.high = np.minimum(1e6, anchor.features + radius)
        # 在对齐预算中预留已准备的训练输入与迭代缓冲区。
        channels = len(calibration.channels)
        prepared_cost = sum(example.scan.count * channels * 9 for example in examples)
        fit_buffers = 16 * anchor.features.nbytes
        remaining = settings.memory - prepared_cost - fit_buffers
        if remaining < 1024:
            raise WorkspaceLimit("训练输入与迭代缓冲区超过预算")
        self.settings = replace(self.settings, memory=remaining)
        right = [(example, prepare(example.scan, calibration)) for example in examples]
        kept: list[tuple[Example, Prepared]] = []
        self.excluded: dict[str, str] = {}
        original = prepare(anchor, calibration)
        for example, sample in right:
            run = prepared_align(original, sample, replace(self.settings, shift=example.shift))
            if run.status == "aligned":
                kept.append((example, sample))
            else:
                self.excluded[example.scan.station] = run.reason or "unreachable"
        require(len(kept) >= learning.minimum, "可对齐训练样本不足")
        require(not learning.strict or not self.excluded, "严格拟合不接受无法对齐的样本")
        self.examples = tuple(kept)
        self.weight = fsum(entry.weight for entry, _ in kept)
        # 人工确认只依赖固定的有效掩码与廊道几何，与模板数值无关，故在拟合前
        # 一次性完成可行性诊断；联合归约对象在每轮评估中复用。
        self.supervision: tuple[SupervisionPlan, ...] = tuple(
            plan_supervision(example.scan.station, example.confirmations, original, sample,
                             replace(self.settings, shift=example.shift))
            for example, sample in self.examples if example.confirmations)
        self._plans = {plan.station: plan for plan in self.supervision}
        # 联合 DP 额外保留一份多状态前向表与逐格命中掩码。
        supervision_cells = fsum(
            plan.reduction.band.cells * (plan.reduction.states + 1) * 8
            for plan in self.supervision if plan.reduction is not None)
        if supervision_cells > remaining:
            raise WorkspaceLimit("人工确认的联合归约状态超过预算")

    def _regularization(self, delta: np.ndarray, derivative: bool) -> Objective:
        learning = self.learning
        z = delta / self.scales
        z = np.where(self.movable, z, 0)
        total = 0.5 * learning.ridge * float(np.sum(z * z))
        dz = learning.ridge * z if derivative else None
        pair = self.movable[1:] & self.movable[:-1]
        # 正则针对相邻样点的变化量，空洞不会被当成零值邻居。
        slope = np.where(pair, z[1:] - z[:-1], 0)
        total += 0.5 * learning.smoothness * float(np.sum(slope * slope))
        if dz is not None:
            dz[1:] += learning.smoothness * slope
            dz[:-1] -= learning.smoothness * slope
            dz /= self.scales
        return Objective(total, dz)

    def evaluate(self, current: Transect, derivative: bool) -> Objective:
        features = prepare(current, self.calibration)
        partial = self._regularization(current.features - self.anchor.features, derivative)
        items = [partial.value]
        for example, sample in self.examples:
            pair_settings = replace(self.settings, shift=example.shift, gradient=derivative)
            alignment = prepared_align(features, sample, pair_settings)
            require(alignment.energy is not None, "数值更新改变了可达性")
            weight = example.weight / self.weight / (current.count + example.scan.count - 1)
            items.append(weight * alignment.energy)
            if derivative:
                assert alignment.left_gradient is not None
                np.add(partial.derivative, weight * alignment.left_gradient, out=partial.derivative)
            plan = self._plans.get(example.scan.station)
            if plan is not None and plan.reduction is not None and plan.status == "applied":
                self._apply_confirmation(features, sample, example, plan, alignment,
                                         derivative, partial, items)
        if partial.derivative is not None:
            partial.derivative[~self.movable] = 0
        return Objective(fsum(items), partial.derivative)

    def _apply_confirmation(self, features: Prepared, sample: Prepared, example: Example,
                            plan: SupervisionPlan, alignment, derivative: bool,
                            partial: Objective, items: list) -> None:
        """联合路径权重相对完整路径族的自由能差，作为同航次确认的监督项。

        系数用样本权重除以总样本权重，再乘以应用区间的平均强度；重复或被隔离
        的区间不进入系数，因此多写同义范围不会放大同一航次的总权重。
        """
        cfg = replace(self.settings, shift=example.shift, gradient=derivative)
        costs = LocalCosts(features, sample, cfg)
        joint = plan.reduction.evaluate(costs, derivative)
        require(joint.logz != float("-inf"), "人工确认的联合路径在迭代中变为不可达")
        # 完整路径配分与对齐能量一致：energy = -T log Z。
        full_logz = -alignment.energy / cfg.temperature
        coefficient = (example.weight / self.weight) * plan.kappa * self.learning.confirmation_scale
        penalty = -cfg.temperature * (joint.logz - full_logz)
        items.append(coefficient * penalty)
        if partial.derivative is not None:
            assert alignment.left_gradient is not None and joint.left_gradient is not None
            # 联合族期望局部代价导数减去完整族期望，即自由能差对模板特征的导数。
            signal = joint.left_gradient - alignment.left_gradient
            np.add(partial.derivative, coefficient * signal, out=partial.derivative)

    def move(self, current: Transect, direction: np.ndarray, rate: float) -> Transect:
        next_features = np.clip(current.features - rate * direction, self.low, self.high)
        next_features[~self.movable] = current.features[~self.movable]
        return _profile(current, next_features)


def fit_template(anchor: Transect, examples: Iterable[Example], calibration: Calibration,
                 settings: Settings | None = None, options: FitOptions | None = None,
                 start: Transect | None = None) -> FitResult:
    samples = tuple(sorted(examples, key=lambda entry: entry.scan.station))
    require(1 <= len(samples) <= 512, "需要 1 至 512 个拟合样本")
    require(len({example.scan.station for example in samples}) == len(samples), "拟合样本编号重复")
    calibration.indices(anchor)
    learning = options or FitOptions()
    context = FitContext(anchor, samples, calibration, settings or Settings(), learning)
    profile = start or anchor
    require(profile.station == anchor.station and profile.channels == anchor.channels
            and np.array_equal(profile.metres, anchor.metres)
            and np.array_equal(profile.valid, anchor.valid), "续拟合轮廓与原坐标系不同")
    require(bool(np.all((profile.features >= context.low) & (profile.features <= context.high))),
            "续拟合轮廓超出原拟合范围")
    require(bool(np.all(profile.features[~context.movable] == anchor.features[~context.movable])),
            "续拟合修改了冻结的特征")
    history: list[Iteration] = []
    outcome = "iteration-limit"
    for index in range(learning.iterations):
        at = context.evaluate(profile, True)
        assert at.derivative is not None
        direction = at.derivative * context.scales**2
        norm = float(np.linalg.norm(at.derivative * context.scales))
        if norm <= learning.tolerance:
            outcome = "stationary"
            break
        rate = learning.initial_rate
        for trial in range(learning.backtracks + 1):
            candidate = context.move(profile, direction, rate)
            change = candidate.features - profile.features
            expected = float(-np.sum(change * at.derivative))
            if expected > 0:
                loss = context.evaluate(candidate, False).value
                if loss <= at.value - 1e-4 * expected:
                    profile = candidate
                    history.append(Iteration(index + 1, loss, norm, rate, trial + 1))
                    break
            rate *= 0.5
        else:
            outcome = "step-unavailable"
            break
    return FitResult(profile, tuple(example.scan.station for example, _ in context.examples),
                     context.excluded, tuple(history), outcome, context.supervision)
