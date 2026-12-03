"""人工确认联合监督的单元测试：联合路径权重、冲突、弱证据、重复登记与续算。"""
import math
import unittest
from dataclasses import replace

import numpy as np

from lakewarp import Settings, Transect
from lakewarp.calibration import Calibration, prepare
from lakewarp.contracts import InvalidInput
from lakewarp.cost import LocalCosts
from lakewarp.corridor import corridor
from lakewarp.learning import Training, read_state, train, write_state
from lakewarp.supervision import (
    AMBIGUOUS, APPLIED, UNREACHABLE, Confirmation, JointReduction,
    diagnose_examples, plan_supervision,
)
from lakewarp.synthetic import fit_document, winter
from lakewarp.template import Example, FitOptions, fit_template


def grid_scan(label, n, channels=("c",), seed=0):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, len(channels)))
    return Transect(label, channels, np.arange(n, dtype=float), values,
                    np.ones((n, len(channels)), bool))


def enumerate_routes(cost, cfg, n_left, n_right):
    routes = []

    def rec(i, j, route, total):
        route = route + [(i, j)]
        if (i, j) == (n_left - 1, n_right - 1):
            routes.append((route, total))
            return
        if i < n_left - 1 and j < n_right - 1 and np.isfinite(cost[i + 1, j + 1]):
            rec(i + 1, j + 1, route, total + cost[i + 1, j + 1])
        if i < n_left - 1 and np.isfinite(cost[i + 1, j]):
            rec(i + 1, j, route, total + cfg.step_left + cost[i + 1, j])
        if j < n_right - 1 and np.isfinite(cost[i, j + 1]):
            rec(i, j + 1, route, total + cfg.step_right + cost[i, j + 1])

    rec(0, 0, [], cost[0, 0])
    return routes


class JointReductionTest(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(radius=100, temperature=0.63, min_weight=0.01,
                            step_left=0.2, step_right=0.3)
        self.cal = Calibration(("c",), [0.0], [1.0], [1.0], [0])
        rng = np.random.default_rng(7)
        self.n_left, self.n_right = 5, 6
        self.left = grid_scan("L", self.n_left, seed=1)
        self.right = Transect("R", ("c",), np.arange(self.n_right, dtype=float),
                              rng.normal(size=(self.n_right, 1)),
                              np.ones((self.n_right, 1), bool))
        self.lp, self.rp = prepare(self.left, self.cal), prepare(self.right, self.cal)
        self.band = corridor(self.left, self.right, self.cfg)
        self.costs = LocalCosts(self.lp, self.rp, self.cfg)
        self.matrix = np.full((self.n_left, self.n_right), np.inf)
        for span in self.band:
            self.matrix[span.row, span.columns] = self.costs.row(span).values
        self.routes = enumerate_routes(self.matrix, self.cfg, self.n_left, self.n_right)

    def _brute(self, windows):
        def touches(route, window):
            return any(window.start_row <= i < window.stop_row
                       and window.low <= self.right.metres[j] <= window.high
                       for i, j in route)

        joint = [r for r in self.routes if all(touches(r[0], w) for w in windows)]
        if not joint:
            return None, None
        best = min(r[1] for r in joint)
        logz = math.log(sum(math.exp(-(r[1] - best) / self.cfg.temperature) for r in joint)) \
            - best / self.cfg.temperature
        z = sum(math.exp(-(r[1] - best) / self.cfg.temperature) for r in joint)
        marginal = np.zeros((self.n_left, self.n_right))
        for route, value in joint:
            weight = math.exp(-(value - best) / self.cfg.temperature) / z
            for i, j in route:
                marginal[i, j] += weight
        return logz, marginal

    def _check(self, windows):
        reduction = JointReduction(self.band, windows, self.cfg, self.right.metres)
        outcome = reduction.evaluate(
            LocalCosts(self.lp, self.rp, replace(self.cfg, gradient=True)), True)
        logz, marginal = self._brute(windows)
        if logz is None:
            self.assertEqual(outcome.logz, float("-inf"))
            return
        self.assertAlmostEqual(outcome.logz, logz, places=11)
        dense = np.zeros((self.n_left, self.n_right))
        for span in self.band:
            dense[span.row, span.columns] = outcome.probability[span.bucket]
        np.testing.assert_allclose(dense, marginal, atol=1e-12)
        # 联合自由能对左侧特征的梯度与有限差分一致。
        h = 1e-6
        for i in range(self.n_left):
            def free_energy(features):
                scan = Transect(self.left.station, self.left.channels, self.left.metres,
                                features, self.left.valid)
                local = LocalCosts(prepare(scan, self.cal), self.rp,
                                   replace(self.cfg, gradient=False))
                return -self.cfg.temperature * reduction.evaluate(local, False).logz
            direction = np.zeros_like(self.left.features)
            direction[i, 0] = 1
            numeric = (free_energy(self.left.features + h * direction)
                       - free_energy(self.left.features - h * direction)) / (2 * h)
            self.assertAlmostEqual(float(numeric), outcome.left_gradient[i, 0], delta=2e-7)

    def test_single_and_multiple_windows_match_enumeration(self):
        self._check((Confirmation("一", 0, 2, 1, 3),))
        self._check((Confirmation("一", 0, 2, 1, 3),
                     Confirmation("二", 2, 5, 0, 2)))
        self._check((Confirmation("一", 1, 3, 2, 4),
                     Confirmation("二", 3, 5, 0, 1)))

    def test_joint_unreachable_when_no_common_path(self):
        # 首行被推到最右列，后续无法再到达终点列。
        windows = (Confirmation("顶", 0, 1, self.n_right - 1, self.n_right - 1),
                   Confirmation("底", 1, self.n_left, 0, 1))
        self._check(windows)


class SupervisionPlanTest(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(radius=2.0, temperature=0.5, min_weight=0.1,
                            step_left=0.5, step_right=0.5)
        self.cal = Calibration(("红",), [0.0], [1.0], [1.0], [0])
        self.left = grid_scan("L", 3, ("红",), seed=3)
        self.right = grid_scan("R", 5, ("红",), seed=4)
        self.lp, self.rp = prepare(self.left, self.cal), prepare(self.right, self.cal)

    def _plan(self, windows):
        return plan_supervision("R", tuple(windows), self.lp, self.rp, self.cfg)

    def test_each_window_reachable_but_no_common_path_is_conflict(self):
        top = Confirmation("顶", 0, 1, 2, 2)
        low = Confirmation("低", 1, 3, 0, 1)
        alone_top = self._plan((top,))
        alone_low = self._plan((low,))
        self.assertEqual(alone_top.status, APPLIED)
        self.assertEqual(alone_low.status, APPLIED)
        conflict = self._plan((top, low))
        self.assertEqual(conflict.status, "conflict")
        self.assertEqual(conflict.reason, "strong-confirmations-incompatible")
        self.assertIsNone(conflict.reduction)
        self.assertTrue(all(row.status == AMBIGUOUS and row.reason == "joint-conflict"
                            for row in conflict.windows))

    def test_weak_evidence_participates_or_is_isolated_without_dropping_strong(self):
        top = Confirmation("顶", 0, 1, 2, 2, 1.0)
        low = Confirmation("低", 1, 3, 0, 1, 0.4)
        plan = self._plan((top, low))
        self.assertEqual(plan.status, APPLIED)
        self.assertEqual([w.label for w in plan.applied], ["顶"])
        weak = next(row for row in plan.windows if row.label == "低")
        self.assertEqual(weak.status, AMBIGUOUS)
        self.assertEqual(weak.reason, "joint-conflict")
        self.assertAlmostEqual(plan.kappa, 1.0)
        # 弱证据与硬确认兼容时按平均强度部分参与。
        wide = Confirmation("宽", 0, 3, 0, 4, 0.5)
        mild = self._plan((wide,))
        self.assertEqual(mild.status, APPLIED)
        self.assertAlmostEqual(mild.kappa, 0.5)

    def test_unreachable_window_is_reported_as_excluded_evidence(self):
        plan = self._plan((Confirmation("远", 0, 1, 40, 41),))
        self.assertEqual(plan.status, UNREACHABLE)
        self.assertEqual(plan.windows[0].status, UNREACHABLE)
        self.assertIn(plan.windows[0].reason,
                      ("outside-corridor", "no-supported-cell", "missing-route"))

    def test_duplicate_and_overlapping_registrations_are_ambiguous(self):
        plan = self._plan((
            Confirmation("甲", 0, 1, 0, 1),
            Confirmation("甲副本", 0, 1, 0, 1),
            Confirmation("交叠", 0, 2, 0, 1),
        ))
        status = {row.label: (row.status, row.reason) for row in plan.windows}
        self.assertEqual(status["甲副本"], (AMBIGUOUS, "duplicate-range"))
        self.assertEqual(status["交叠"], (AMBIGUOUS, "overlapping-range"))
        self.assertEqual(status["甲"][0], APPLIED)

    def test_duplicate_does_not_inflate_weight(self):
        once = self._plan((Confirmation("甲", 0, 3, 0, 4),))
        twice = self._plan((
            Confirmation("甲", 0, 3, 0, 4),
            Confirmation("甲副本", 0, 3, 0, 4),
        ))
        self.assertEqual(once.kappa, twice.kappa)
        self.assertEqual(len(twice.applied), 1)

    def test_invalid_confirmation_contracts(self):
        with self.assertRaises(InvalidInput):
            self._plan((Confirmation("a", 0, 1, 0, 1), Confirmation("a", 1, 2, 0, 1)))
        with self.assertRaises(InvalidInput):
            plan_supervision("R", (Confirmation("越界", 0, 99, 0, 1),),
                             self.lp, self.rp, self.cfg)


class SupervisedFitTest(unittest.TestCase):
    def test_supervision_steers_template_and_backpropagates(self):
        scene = winter(count=22)
        scan = scene.samples[0].scan
        cut = max(2, scan.count // 2)
        confirmations = (
            Confirmation("上游", 0, cut, float(scan.metres[0]), float(scan.metres[-1])),
            Confirmation("下游", cut, scan.count, float(scan.metres[0]), float(scan.metres[-1])),
        )
        examples = tuple(
            Example(e.scan, e.weight, e.shift, confirmations if k == 0 else ())
            for k, e in enumerate(scene.samples))
        options = FitOptions(iterations=4)
        supervised = fit_template(scene.anchor, examples, scene.calibration,
                                  scene.preferences, options)
        plain = fit_template(scene.anchor, scene.samples, scene.calibration,
                             scene.preferences, options)
        self.assertTrue(np.any(supervised.profile.features != plain.profile.features))
        self.assertEqual(supervised.supervision[0].status, APPLIED)
        # 学习坐标、缺失掩码与波段保持不变。
        np.testing.assert_array_equal(supervised.profile.metres, scene.anchor.metres)
        np.testing.assert_array_equal(supervised.profile.valid, scene.anchor.valid)
        self.assertEqual(supervised.profile.channels, scene.anchor.channels)
        # 零监督系数时与无监督拟合完全一致。
        zero = fit_template(scene.anchor, examples, scene.calibration, scene.preferences,
                            replace(options, confirmation_scale=0.0))
        np.testing.assert_allclose(zero.profile.features, plain.profile.features, atol=1e-12)

    def test_conflicting_sample_keeps_alignment_evidence(self):
        # 受控网格：每条确认单独可达，但强制首行到最右列后无法再回到终点列。
        cfg = Settings(radius=100, temperature=0.5, min_weight=0.01)
        cal = Calibration(("红",), [0.0], [1.0], [1.0], [0])
        anchor = grid_scan("初期", 3, ("红",), seed=11)
        scan = grid_scan("复测", 5, ("红",), seed=12)
        conflict = (
            Confirmation("顶", 0, 1, 4.0, 4.0),
            Confirmation("底", 1, 3, 0.0, 1.0),
        )
        example = Example(scan, 1.0, 0, conflict)
        result = fit_template(anchor, (example,), cal, cfg,
                              FitOptions(iterations=2, minimum=1))
        plan = next(p for p in result.supervision if p.station == scan.station)
        self.assertEqual(plan.status, "conflict")
        # 对齐证据仍参与训练，样带没有被排除。
        self.assertIn(scan.station, result.examples)
        self.assertEqual(result.excluded, {})

    def test_round_losses_exported_and_resume_verifies_confirmation_material(self):
        import tempfile
        from pathlib import Path
        scene = winter(count=16)
        document = fit_document(scene)
        document["options"] = {"iterations": 2}
        contract = Training.from_json(document)
        first = train(contract)
        self.assertTrue(first.rounds[-1].steps)
        self.assertEqual(Training.from_json(document).fingerprint(), contract.fingerprint())
        with tempfile.TemporaryDirectory() as folder:
            state_path = Path(folder) / "state.json"
            write_state(state_path, first)
            second = train(contract, read_state(state_path, contract))
            self.assertEqual(len(second.rounds), 2)
            self.assertEqual(second.supervision, first.supervision)
            # 改动确认材料后合同指纹变化，旧状态不得续算。
            changed = fit_document(scene)
            changed["options"] = {"iterations": 2}
            changed["samples"][0]["confirmations"][0]["high"] += 1.0
            new_contract = Training.from_json(changed)
            self.assertNotEqual(new_contract.fingerprint(), contract.fingerprint())
            with self.assertRaises(InvalidInput):
                read_state(state_path, new_contract)


class DiagnoseTest(unittest.TestCase):
    def test_diagnose_lists_usable_and_blocked_samples(self):
        scene = winter(count=15)
        anchor = prepare(scene.anchor, scene.calibration)
        plans = diagnose_examples(anchor, scene.samples, scene.preferences)
        self.assertTrue(plans)
        self.assertTrue(all(plan.status == APPLIED for plan in plans))
        reports = [plan.report() for plan in plans]
        self.assertTrue(all("confirmations" in row for row in reports))


if __name__ == "__main__":
    unittest.main()
