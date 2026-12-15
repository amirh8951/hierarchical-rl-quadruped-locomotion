"""Tests for quadruped/utils/metrics.py.

Every expected value here is computed by hand in the test, never by running the
implementation and pasting what came out. A metric test that asserts the code
agrees with itself proves nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from quadruped.utils.metrics import (
    GRAVITY,
    EpisodeAccumulator,
    RunAccumulator,
    cost_of_transport,
    cost_of_transport_instant,
    electrical_power,
    foot_slip,
    format_value,
    mechanical_power,
    rmse,
)


# --------------------------------------------------------------------- power --
def test_abs_power_charges_for_braking_and_positive_power_does_not():
    tau = np.array([2.0, -3.0])
    qd = np.array([1.0, 1.0])          # second joint brakes: tau*qd = -3 W
    # abs:      |2*1| + |-3*1| = 5
    # positive: max(0,2) + max(0,-3) = 2
    assert mechanical_power(tau, qd, "abs") == pytest.approx(5.0)
    assert mechanical_power(tau, qd, "positive") == pytest.approx(2.0)


def test_unknown_power_convention_is_rejected():
    with pytest.raises(ValueError, match="convention"):
        mechanical_power(np.zeros(3), np.zeros(3), "electrical")


def test_electrical_power_adds_ohmic_loss():
    tau = np.array([2.0, -3.0])
    qd = np.array([1.0, 1.0])
    alpha = 0.5
    # positive mech = 2.0; joule = 0.5 * (4 + 9) = 6.5
    assert electrical_power(tau, qd, alpha) == pytest.approx(8.5)


def test_electrical_power_is_nonzero_when_standing_still():
    """A standing robot burns no mechanical power but does get hot."""
    tau = np.full(12, 5.0)
    qd = np.zeros(12)
    assert mechanical_power(tau, qd, "abs") == pytest.approx(0.0)
    assert electrical_power(tau, qd, 0.1) == pytest.approx(0.1 * 12 * 25.0)


def test_negative_joule_coefficient_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        electrical_power(np.zeros(3), np.zeros(3), -1.0)


# ----------------------------------------------------------------- transport --
def test_cost_of_transport_matches_the_hand_computation():
    # 100 J to move 13.741 kg two metres.
    cot = cost_of_transport(100.0, 13.741, 2.0)
    assert cot == pytest.approx(100.0 / (13.741 * GRAVITY * 2.0))


def test_cost_of_transport_is_nan_when_the_robot_did_not_travel():
    """Regression: the on-rack runs used to report CoT = 972431.

    A robot that did not move has no cost *per metre*. Returning nan makes any
    table containing it visibly nan rather than silently wrong.
    """
    assert np.isnan(cost_of_transport(500.0, 13.741, 0.0))
    assert np.isnan(cost_of_transport(500.0, 13.741, 0.001))
    assert np.isfinite(cost_of_transport(500.0, 13.741, 1.0))


def test_cost_of_transport_distance_threshold_is_the_boundary():
    assert np.isnan(cost_of_transport(1.0, 1.0, 0.09, min_distance=0.1))
    assert np.isfinite(cost_of_transport(1.0, 1.0, 0.11, min_distance=0.1))


def test_instantaneous_cost_of_transport_is_gated_on_speed():
    assert np.isnan(cost_of_transport_instant(120.0, 13.741, 0.0))
    assert cost_of_transport_instant(120.0, 13.741, 0.5) == pytest.approx(
        120.0 / (13.741 * GRAVITY * 0.5)
    )


def test_cost_of_transport_is_sign_agnostic():
    """Walking backwards a metre costs the same per metre as forwards."""
    assert cost_of_transport(50.0, 10.0, -2.0) == cost_of_transport(50.0, 10.0, 2.0)


# ---------------------------------------------------------------------- slip --
def test_only_feet_in_contact_at_both_samples_count_as_slipping():
    prev = np.zeros((4, 3))
    now = np.array([[0.03, 0.04, 0.0]] * 4)     # every foot moved 5 cm
    contact_prev = np.array([1, 1, 0, 0])
    contact = np.array([1, 0, 1, 0])
    slip = foot_slip(now, prev, contact, contact_prev)
    # Only leg 0 was loaded at both samples.
    assert slip == pytest.approx([0.05, 0.0, 0.0, 0.0])


def test_slip_ignores_vertical_settling():
    """A loaded foot sinking into compliant terrain has not slid."""
    prev = np.zeros((4, 3))
    now = np.array([[0.0, 0.0, -0.02]] * 4)
    slip = foot_slip(now, prev, np.ones(4), np.ones(4))
    assert slip == pytest.approx(np.zeros(4))


# ---------------------------------------------------------------- statistics --
def test_rmse_matches_the_hand_computation():
    assert rmse([3.0, 4.0]) == pytest.approx(np.sqrt(12.5))
    assert np.isnan(rmse([]))


# ------------------------------------------------------- episode accumulator --
def _step(acc: EpisodeAccumulator, *, xy=(0.0, 0.0), power=None, tau=None,
          qd=None, contact=(1, 1, 1, 1), foot_pos=None, command=(0.0, 0.0, 0.0),
          vel=(0.0, 0.0, 0.0), gait_index=None, height=0.3):
    acc.update(
        tau=np.zeros(12) if tau is None else np.asarray(tau, dtype=float),
        qd=np.zeros(12) if qd is None else np.asarray(qd, dtype=float),
        base_pos=np.array([xy[0], xy[1], height]),
        base_rpy=np.zeros(3),
        base_lin_vel_local=np.asarray(vel, dtype=float),
        base_ang_vel_local=np.zeros(3),
        command=np.asarray(command, dtype=float),
        foot_pos=np.zeros((4, 3)) if foot_pos is None else np.asarray(foot_pos, dtype=float),
        foot_contact=np.asarray(contact, dtype=float),
        gait_index=gait_index,
        power_w=power,
    )


def test_energy_is_power_integrated_over_time():
    acc = EpisodeAccumulator(mass_kg=10.0, dt=0.02)
    for _ in range(50):                      # 50 steps * 0.02 s = 1.0 s
        _step(acc, power=100.0)
    assert acc.energy_j == pytest.approx(100.0)      # 100 W for 1 s
    assert acc.summary()["mean_power_w"] == pytest.approx(100.0)


def test_path_length_and_net_displacement_differ_on_a_closed_loop():
    """Walk a 1 m square: path length 4 m, net displacement 0."""
    acc = EpisodeAccumulator(mass_kg=10.0, dt=0.02)
    for xy in [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]:
        _step(acc, xy=xy)
    s = acc.summary()
    assert s["path_length_m"] == pytest.approx(4.0)
    assert s["net_displacement_m"] == pytest.approx(0.0)
    assert s["straightness"] == pytest.approx(0.0)


def test_straightness_is_one_for_a_straight_line():
    acc = EpisodeAccumulator(mass_kg=10.0, dt=0.02)
    for i in range(5):
        _step(acc, xy=(0.5 * i, 0.0))
    assert acc.summary()["straightness"] == pytest.approx(1.0)


def test_episode_cost_of_transport_matches_energy_over_mgd():
    acc = EpisodeAccumulator(mass_kg=13.741, dt=0.02)
    for i in range(101):                     # travels 1.0 m in 101 samples
        _step(acc, xy=(0.01 * i, 0.0), power=100.0)
    s = acc.summary()
    assert s["path_length_m"] == pytest.approx(1.0)
    # 101 update() calls each integrate one dt of power.
    assert s["energy_j"] == pytest.approx(101 * 100.0 * 0.02)
    assert s["cost_of_transport"] == pytest.approx(
        s["energy_j"] / (13.741 * GRAVITY * 1.0)
    )


def test_on_rack_episode_reports_nan_cost_of_transport():
    """Regression for the CoT = 972431 bug, at the accumulator level."""
    acc = EpisodeAccumulator(mass_kg=13.741, dt=0.02)
    for _ in range(200):
        _step(acc, xy=(0.0, 0.0), power=140.0)   # burning power, going nowhere
    s = acc.summary()
    assert s["energy_j"] > 0.0
    assert np.isnan(s["cost_of_transport"])


def test_velocity_tracking_rmse_uses_the_command_error():
    acc = EpisodeAccumulator(mass_kg=10.0, dt=0.02)
    for _ in range(10):
        _step(acc, command=(0.5, 0.0, 0.0), vel=(0.4, 0.0, 0.0))
    assert acc.summary()["vel_tracking_rmse"] == pytest.approx(0.1)


def test_slip_accumulates_only_for_loaded_feet():
    acc = EpisodeAccumulator(mass_kg=10.0, dt=0.02)
    feet = np.zeros((4, 3))
    _step(acc, foot_pos=feet, contact=(1, 0, 0, 0))
    feet2 = feet.copy()
    feet2[:, 0] = 0.01                       # every foot slid 1 cm
    _step(acc, foot_pos=feet2, contact=(1, 0, 0, 0))
    assert acc.slip_m == pytest.approx(0.01)


def test_gait_usage_is_a_normalised_histogram():
    acc = EpisodeAccumulator(mass_kg=10.0, dt=0.02, n_gaits=4)
    for i in range(10):
        _step(acc, gait_index=1 if i < 7 else 3)
    s = acc.summary()
    assert s["gait_usage_1"] == pytest.approx(0.7)
    assert s["gait_usage_3"] == pytest.approx(0.3)
    assert sum(s[f"gait_usage_{i}"] for i in range(4)) == pytest.approx(1.0)


def test_empty_episode_summary_does_not_explode():
    assert EpisodeAccumulator(mass_kg=10.0, dt=0.02).summary() == {"steps": 0}


def test_reset_clears_every_running_total():
    acc = EpisodeAccumulator(mass_kg=10.0, dt=0.02)
    for i in range(5):
        _step(acc, xy=(0.1 * i, 0.0), power=50.0)
    acc.fell = True
    acc.reset()
    assert acc.steps == 0
    assert acc.energy_j == 0.0
    assert acc.path_length_m == 0.0
    assert acc.slip_m == 0.0
    assert acc.fell is False


def test_electrical_convention_requires_a_coefficient():
    with pytest.raises(ValueError, match="joule_coefficient"):
        EpisodeAccumulator(mass_kg=10.0, dt=0.02, power_convention="electrical")
    # ...and is accepted once supplied.
    EpisodeAccumulator(
        mass_kg=10.0, dt=0.02, power_convention="electrical", joule_coefficient=0.1
    )


def test_unknown_power_convention_is_rejected_at_construction():
    with pytest.raises(ValueError, match="power_convention"):
        EpisodeAccumulator(mass_kg=10.0, dt=0.02, power_convention="magic")


# ----------------------------------------------------------- run accumulator --
def _episode(cot: float, fell: float = 0.0) -> dict[str, float]:
    return {"steps": 100.0, "cost_of_transport": cot, "fell": fell}


def test_run_accumulator_skips_nan_and_records_the_contributing_count():
    run = RunAccumulator()
    run.extend([_episode(1.0), _episode(2.0), _episode(float("nan"))])
    s = run.summary()
    assert s["episodes"] == 3.0
    assert s["cost_of_transport_mean"] == pytest.approx(1.5)   # nan excluded
    assert s["cost_of_transport_n"] == 2.0                     # ...and disclosed


def test_run_accumulator_omits_the_count_when_nothing_was_dropped():
    run = RunAccumulator()
    run.extend([_episode(1.0), _episode(3.0)])
    s = run.summary()
    assert s["cost_of_transport_mean"] == pytest.approx(2.0)
    assert "cost_of_transport_n" not in s


def test_run_accumulator_reports_fall_rate():
    run = RunAccumulator()
    run.extend([_episode(1.0, fell=1.0), _episode(1.0), _episode(1.0), _episode(1.0)])
    assert run.fall_rate == pytest.approx(0.25)


def test_run_accumulator_ignores_empty_episodes():
    run = RunAccumulator()
    run.add({"steps": 0})
    assert len(run) == 0
    assert np.isnan(run.fall_rate)


def test_all_nan_column_stays_nan_rather_than_erroring():
    run = RunAccumulator()
    run.extend([_episode(float("nan")), _episode(float("nan"))])
    assert np.isnan(run.summary()["cost_of_transport_mean"])


# -------------------------------------------------------------------- render --
def test_nan_renders_as_a_dash_not_as_a_number():
    assert format_value(float("nan")).strip() == "—"
    assert format_value(1.5).strip() == "1.50"
