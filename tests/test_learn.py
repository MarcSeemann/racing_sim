"""Self-taught driver (evolution strategies): network, episodes, training checkpoints."""
import dataclasses

import numpy as np
import pytest

from carsim import learn
from carsim.learn import N_OBS, EpisodeConfig, LearnedDriver, Policy, TrainConfig, run_episode, train


def test_policy_outputs_are_bounded():
    pol = Policy(N_OBS).init_random(np.random.default_rng(0))
    out = pol.act(np.random.default_rng(1).standard_normal(N_OBS) * 5)
    assert out.shape == (learn.N_ACT,) and np.all(np.abs(out) <= 1.0)
    assert pol.size == len(pol.theta)


def test_episode_ends_and_scores_progress():
    pol = Policy(N_OBS).init_random(np.random.default_rng(0))
    fit, info = run_episode(pol.theta, EpisodeConfig(track="short", max_time=5.0))
    assert np.isfinite(fit) and info["time"] <= 5.0 + 0.05
    assert info["reason"] in ("time", "off track", "stuck", "lap", "barrier", "disqualified")


def test_random_start_places_the_car_on_track():
    tr = learn.TRACKS["short"]()
    zero = np.zeros(Policy(N_OBS).size)  # outputs 0: no steer, no pedal -> coasts straight on
    fit, info, rows = run_episode(zero, EpisodeConfig(track="short", max_time=1.0, start_s=500.0,
                                                      start_speed=20.0), record=True)
    x, y = rows[0][1], rows[0][2]
    i = tr.index_at(500.0)
    assert np.hypot(x - tr.x[i], y - tr.y[i]) < 25.0
    assert info["progress"] > 10.0


def test_training_saves_checkpoints_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "RUNS_DIR", tmp_path)
    cfg = TrainConfig(track="short", population=4, starts=1, start_time=2.0,
                      episode=EpisodeConfig(track="short", max_time=3.0))
    train(cfg, workers=1, generations=2, log=lambda *a: None)
    d = np.load(tmp_path / "short" / "checkpoint.npz")
    assert int(d["gen"]) == 2
    assert (tmp_path / "short" / "policy.npy").exists()
    lines = (tmp_path / "short" / "progress.csv").read_text().strip().splitlines()
    assert len(lines) == 3  # header + 2 generations
    train(cfg, workers=1, generations=3, log=lambda *a: None)  # resumes: one more generation
    assert int(np.load(tmp_path / "short" / "checkpoint.npz")["gen"]) == 3
    drv = LearnedDriver(learn.TRACKS["short"](), "short")
    assert drv.policy.theta.shape == (Policy(N_OBS).size,)


def test_server_drives_with_the_learned_policy(tmp_path, monkeypatch):
    from carsim.server import Session
    monkeypatch.setattr(learn, "RUNS_DIR", tmp_path)
    (tmp_path / "short").mkdir()
    np.save(tmp_path / "short" / "policy.npy", Policy(N_OBS).init_random(np.random.default_rng(3)).theta)
    sess = Session(track="short", fuel=5.0, learned=True)
    sess.step(2000)
    msg = sess.state_message()
    assert sess.track_message()["learned"] is True
    assert msg["t"] == pytest.approx(2.0, abs=1e-6)


def test_distance_cap_ends_the_episode():
    zero = np.zeros(Policy(N_OBS).size)  # coasts straight on from the line
    fit, info = run_episode(zero, EpisodeConfig(track="short", max_time=30.0, start_speed=20.0,
                                                max_distance=60.0))
    assert info["reason"] == "distance"
    assert 60.0 <= info["progress"] < 70.0


def test_crash_costs_a_penalty_and_surviving_beats_crashing():
    pol = Policy(N_OBS).init_random(np.random.default_rng(0))  # random net: leaves the track quickly
    base = EpisodeConfig(track="short", max_time=10.0)
    f0, i0 = run_episode(pol.theta, base)
    assert i0["reason"] in ("off track", "stuck", "barrier", "disqualified")
    f1, _ = run_episode(pol.theta, EpisodeConfig(track="short", max_time=10.0, crash_penalty=250.0))
    assert f1 == pytest.approx(f0 - 250.0)
    # a slow run that survives the whole distance outscores a faster run that crashes before it
    zero = np.zeros(Policy(N_OBS).size)
    fs, info = run_episode(zero, EpisodeConfig(track="short", max_time=30.0, start_speed=15.0,
                                               max_distance=50.0, crash_penalty=250.0))
    assert info["reason"] == "distance" and fs > f1


def test_time_bonus_only_when_the_distance_is_reached():
    zero = np.zeros(Policy(N_OBS).size)
    kw = dict(track="short", max_time=30.0, start_speed=20.0, max_distance=60.0)
    f_plain, i = run_episode(zero, EpisodeConfig(**kw))
    f_bonus, _ = run_episode(zero, EpisodeConfig(**kw, time_bonus=10.0, ref_speed=10.0))
    assert f_bonus == pytest.approx(f_plain + 10.0 * max(0.0, 60.0 / 10.0 - i["time"]))
    assert f_bonus > f_plain


# ---- phase 13: realistic training car, 3 laps, migration, several tracks ---------------------
def test_training_car_is_the_3d_car():
    from carsim.learn import make_car
    tr = learn.TRACKS["short"]()
    car = make_car(tr, EpisodeConfig(track="short"), i=500)
    assert car.cond is not None and car.p.tyre_thermals and car.fuel == pytest.approx(40.0)
    assert car.cond.i == 500  # surface lookups start where the car is
    assert np.any(car.cond.line_offset != 0)  # rubber lies on the racing line
    assert car.p.chassis.actuator_limits and car.p.brakes.thermal


def test_migrated_weights_drive_exactly_like_the_old_network():
    from carsim.learn import OBS_NAMES, OBS_V1, migrate_theta
    rng = np.random.default_rng(4)
    old = Policy(len(OBS_V1)).init_random(rng)
    new_theta = migrate_theta(old.theta, OBS_V1)
    new = Policy(len(OBS_NAMES), theta=new_theta)
    obs_old = rng.standard_normal(len(OBS_V1))
    obs_new = np.concatenate([obs_old, rng.standard_normal(len(OBS_NAMES) - len(OBS_V1)) * 3])
    assert np.allclose(old.act(obs_old), new.act(obs_new))


def test_old_run_is_archived_and_training_starts_fresh(tmp_path, monkeypatch):
    from carsim.learn import OBS_V1
    monkeypatch.setattr(learn, "RUNS_DIR", tmp_path)
    d = tmp_path / "short"
    d.mkdir()
    old = Policy(len(OBS_V1)).init_random(np.random.default_rng(5)).theta
    np.savez(d / "checkpoint.npz", theta=old, m=old * 0, v=old * 0, t=7, gen=7, best_theta=old, best_fitness=4000.0)
    np.save(d / "policy.npy", old)
    (d / "progress.csv").write_text("generation,minutes\n7,1.0\n")
    cfg = TrainConfig(track="short", population=2, starts=1, laps=1,
                      episode=EpisodeConfig(track="short", max_time=1.0, laps=1))
    train(cfg, workers=1, generations=1, log=lambda *a: None)
    assert (d / "legacy_1" / "policy.npy").exists() and (d / "legacy_1" / "progress.csv").exists()
    assert int(np.load(d / "checkpoint.npz")["gen"]) == 1
    assert np.load(d / "policy.npy").size == Policy(N_OBS).size
    # carry-over keeps the old weights
    for f in d.glob("*.*"):
        f.unlink()
    np.savez(d / "checkpoint.npz", theta=old, m=old * 0, v=old * 0, t=7, gen=7, best_theta=old, best_fitness=4000.0)
    np.save(d / "policy.npy", old)
    msgs = []
    train(cfg, workers=1, generations=0, log=msgs.append, carry_over=True)
    assert (d / "legacy_2").exists() and any("carrying over" in m for m in msgs)
    # load_policy also understands a legacy policy file (for watching an old driver)
    np.save(d / "policy.npy", old)
    (d / "config.json").unlink(missing_ok=True)
    assert learn.load_policy("short").size == Policy(N_OBS).size


def test_three_lap_score_counts_every_lap_and_rewards_speed():
    from carsim.learn import lap_score
    L = 1100.0
    assert lap_score([30.0], 3, L) == pytest.approx(1000.0)
    assert lap_score([30.0, 28.0], 3, L) == pytest.approx(2000.0)
    fast, slow = lap_score([30.0, 28.0, 28.0], 3, L), lap_score([30.0, 29.0, 29.0], 3, L)
    assert fast > slow > 3000.0


def test_practice_runs_cover_the_laps_and_vary_the_car():
    from carsim.learn import practice_runs
    cfg = TrainConfig(track="short", starts=6, laps=3)
    runs = practice_runs(cfg, np.random.default_rng(0), gen=0)
    L = learn.TRACKS["short"]().length
    assert runs[0].start_s == 0.0 and runs[0].max_distance == pytest.approx(3 * L)
    temps = {r.tyre_temp for r in runs[1:]}
    assert len(temps) == 5 and all(60.0 <= t <= 115.0 for t in temps)


def test_multi_track_training_tests_every_track(tmp_path, monkeypatch):
    from carsim.learn import practice_runs
    monkeypatch.setattr(learn, "RUNS_DIR", tmp_path)
    cfg = TrainConfig(track="short", tracks=("short", "test"), population=2, starts=8, laps=1,
                      episode=EpisodeConfig(max_time=1.0, laps=1))
    assert cfg.run_name() == "multi_short-test"
    rng = np.random.default_rng(1)
    assert practice_runs(cfg, rng, 0)[0].track == "short" and practice_runs(cfg, rng, 1)[0].track == "test"
    assert {r.track for r in practice_runs(cfg, rng, 0)[1:]} == {"short", "test"}
    msgs = []
    cfg.starts = 1
    train(cfg, workers=1, generations=1, log=msgs.append)
    assert (tmp_path / "multi_short-test" / "policy.npy").exists()
    assert "short:" in msgs[-1] and "test:" in msgs[-1]


# ---- harder practice for Monza ------------------------------------------------------------
def test_power_circuits_and_fast_corner_starts_in_practice():
    from carsim.learn import braking_zones, practice_runs
    cfg = TrainConfig(track="random", starts=9, tracks_per_gen=4, power_share=1.0, fast_corner_share=1.0)
    runs = practice_runs(cfg, np.random.default_rng(2), 0)
    assert all(r.track.startswith("power:") for r in runs)
    fast = [r for r in runs[1:] if r.start_speed >= cfg.fast_corner_speed[0]]
    assert len(fast) == 8
    assert braking_zones(learn.TRACKS["monza"]())  # the straight into the first chicane


def test_steer_penalty_costs_fitness_per_radian():
    pol = Policy(N_OBS).init_random(np.random.default_rng(0))
    kw = dict(track="short", max_time=3.0)
    f0, info = run_episode(pol.theta, EpisodeConfig(**kw))
    f1, _ = run_episode(pol.theta, EpisodeConfig(**kw, steer_penalty=5.0))
    assert info["steer_travel"] > 0 and f1 == pytest.approx(f0 - 5.0 * info["steer_travel"])


def test_named_run_goes_to_its_own_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "RUNS_DIR", tmp_path)
    cfg = TrainConfig(track="short", name="exp1", population=2, starts=1, laps=1,
                      episode=EpisodeConfig(track="short", max_time=1.0, laps=1))
    train(cfg, workers=1, generations=1, log=lambda *a: None)
    assert (tmp_path / "exp1" / "policy.npy").exists() and not (tmp_path / "short").exists()


# ---- training fixes after the Monza runs (notebook 04) -------------------------------------
def _info(laps, progress, valid=None):
    return 0.0, {"laps": laps, "progress": progress, "laps_valid": valid or [True] * len(laps)}


def test_selection_puts_laps_before_speed():
    from carsim.learn import selection_score
    tests = [EpisodeConfig(track="short"), EpisodeConfig(track="test")]
    L = [learn._track("short").length, learn._track("test").length]
    fast_easy = [_info([40.0, 40.0, 40.0], 3 * L[0]), _info([], 0.4 * L[1])]  # quick, but off early
    slow_far = [_info([70.0, 70.0, 70.0], 3 * L[0]), _info([90.0], 1.5 * L[1])]  # slower, further
    s_fast = selection_score(fast_easy, tests, 3)
    s_slow = selection_score(slow_far, tests, 3)
    assert s_slow > s_fast  # the old score would rank fast_easy first (its lap time bonus)
    assert s_fast == pytest.approx(3.4, abs=0.01) and s_slow == pytest.approx(4.5, abs=0.01)
    # all laps done everywhere: only then does speed decide, and less than a few metres would
    quick = selection_score([_info([40.0] * 3, 3 * L[0]), _info([80.0] * 3, 3 * L[1])], tests, 3)
    slow = selection_score([_info([60.0] * 3, 3 * L[0]), _info([99.0] * 3, 3 * L[1])], tests, 3)
    assert 6.0 < slow < quick < 6.01
    # a lap with a track-limits violation counts for nothing
    dirty = selection_score([_info([40.0] * 3, 3 * L[0], [True, False, True]), _info([80.0] * 3, 3 * L[1])], tests, 3)
    assert dirty == pytest.approx(5.0, abs=0.01)


def test_reversal_penalty_counts_steering_direction_changes():
    pol = Policy(N_OBS).init_random(np.random.default_rng(0))
    kw = dict(track="short", max_time=3.0)
    f0, info = run_episode(pol.theta, EpisodeConfig(**kw))
    f1, _ = run_episode(pol.theta, EpisodeConfig(**kw, reversal_penalty=4.0))
    assert info["reversals"] >= 0 and f1 == pytest.approx(f0 - 4.0 * info["reversals"])


def test_speed_bonus_pays_more_the_faster_the_run():
    pol = Policy(N_OBS).init_random(np.random.default_rng(0))
    kw = dict(track="short", max_time=3.0, start_speed=20.0)
    f0, info = run_episode(pol.theta, EpisodeConfig(**kw))
    f1, _ = run_episode(pol.theta, EpisodeConfig(**kw, speed_bonus=2.0))
    if info["reason"] in ("off track", "barrier", "disqualified", "stuck"):
        assert f1 == pytest.approx(f0)  # a crash earns no speed bonus
    else:
        v = info["progress"] / info["time"]
        assert f1 == pytest.approx(f0 + 2.0 * info["progress"] * v / learn.SPEED_BONUS_REF)


def test_practice_tracks_are_practised_and_tested_every_generation():
    from carsim.learn import practice_runs, test_configs
    cfg = TrainConfig(track="random", starts=8, tracks_per_gen=4, practice_tracks=("monza",))
    rng = np.random.default_rng(1)
    for gen in range(4):
        runs = practice_runs(cfg, rng, gen)
        assert "monza" in {r.track for r in runs}
        assert sum(not r.track.startswith(("random:", "power:")) for r in runs) <= 3  # 1 of 4 circuits
    assert [practice_runs(cfg, rng, g)[0].track == "monza" for g in range(4)].count(True) == 1  # line run rotates
    assert [t.track for t in test_configs(cfg)][-1] == "monza"


def test_calendar_circuits_cannot_be_practice_tracks(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "RUNS_DIR", tmp_path)
    with pytest.raises(ValueError):
        train(TrainConfig(track="random", practice_tracks=("f1:monza",)), workers=1, generations=1)


def test_progress_keeps_the_columns_of_a_run_started_earlier(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "RUNS_DIR", tmp_path)
    d = tmp_path / "short"
    d.mkdir()
    old_header = learn.PROGRESS_HEADER.rsplit(",", 1)[0]
    (d / "progress.csv").write_text(old_header + "\n")
    cfg = TrainConfig(track="short", population=2, starts=1, laps=1, select="laps",
                      episode=EpisodeConfig(track="short", max_time=1.0, laps=1))
    train(cfg, workers=1, generations=1, log=lambda *a: None)
    lines = (d / "progress.csv").read_text().strip().splitlines()
    assert all(ln.count(",") == old_header.count(",") for ln in lines)
    assert str(np.load(d / "checkpoint.npz")["select"]) == "laps"


def test_steer_smoothing_calms_a_sawing_driver():
    pol = Policy(N_OBS).init_random(np.random.default_rng(0))
    kw = dict(track="short", max_time=4.0, start_speed=20.0)
    _, raw = run_episode(pol.theta, EpisodeConfig(**kw))
    _, smooth = run_episode(pol.theta, EpisodeConfig(**kw, steer_smoothing=0.8))
    assert smooth["steer_travel"] < raw["steer_travel"]


def test_steer_smoothing_and_limits_penalty_reach_practice_tests_and_the_saved_run(tmp_path, monkeypatch):
    from carsim.learn import practice_runs
    cfg = TrainConfig(track="random", starts=3, steer_smoothing=0.6, limits_penalty=400.0)
    runs = practice_runs(cfg, np.random.default_rng(0), 0)
    assert all(r.steer_smoothing == 0.6 and r.limits_penalty == 400.0 for r in runs)
    monkeypatch.setattr(learn, "RUNS_DIR", tmp_path)
    cfg = TrainConfig(track="short", population=2, starts=1, laps=1, steer_smoothing=0.6,
                      episode=EpisodeConfig(track="short", max_time=1.0, laps=1))
    train(cfg, workers=1, generations=1, log=lambda *a: None)
    assert learn.run_driver(tmp_path / "short")["steer_smoothing"] == 0.6
    assert LearnedDriver(learn.TRACKS["short"](), "short").driver["steer_smoothing"] == 0.6
    with pytest.raises(ValueError):
        train(TrainConfig(track="short", steer_smoothing=1.0), workers=1, generations=1)


def test_command_penalty_costs_fitness_per_unit_of_command_change():
    pol = Policy(N_OBS).init_random(np.random.default_rng(0))
    kw = dict(track="short", max_time=3.0)
    f0, info = run_episode(pol.theta, EpisodeConfig(**kw))
    f1, _ = run_episode(pol.theta, EpisodeConfig(**kw, command_penalty=3.0))
    assert info["command_travel"] > 0 and f1 == pytest.approx(f0 - 3.0 * info["command_travel"])


def test_physics_guide_asks_for_braking_before_monzas_first_chicane():
    from carsim.learn import GUIDE_OBS, guidance, guide_obs, make_car
    tr = learn._track("monza")
    car = make_car(tr, EpisodeConfig(track="monza"), 0)
    g = guidance(tr, car.p)
    assert g["v"][tr.index_at(500)] * 3.6 > 280 and g["v"][tr.index_at(900)] * 3.6 < 180  # straight vs chicane
    s = car.state
    obs = {}
    for at in (300.0, 750.0):
        j = tr.index_at(at)
        s.x, s.y, s.psi = float(tr.x[j]), float(tr.y[j]), float(tr.heading[j])
        car.set_speed(85.0)
        obs[at] = dict(zip(GUIDE_OBS, guide_obs(car, tr, j)))
    assert obs[300.0]["brake_need"] == 0.0  # flat out: nothing to brake for yet
    assert obs[750.0]["brake_need"] > 0.2 and obs[750.0]["target_speed_150"] < -1  # the chicane is coming
    assert len(learn.observe(car, tr, tr.index_at(750.0))) == learn.N_OBS


def test_pace_penalty_charges_metres_driven_below_the_guides_speed():
    pol = Policy(N_OBS).init_random(np.random.default_rng(0))
    kw = dict(track="short", max_time=3.0)
    f0, info0 = run_episode(pol.theta, EpisodeConfig(**kw))
    f1, info = run_episode(pol.theta, EpisodeConfig(**kw, pace_penalty=0.5))
    assert info0["pace_lag"] == 0.0  # not computed without the penalty
    assert 0 < info["pace_lag"] <= max(info["progress"], 0) + 1e-9  # at most one metre per metre driven
    assert f1 == pytest.approx(f0 - 0.5 * info["pace_lag"])


def test_edge_penalty_grows_with_how_far_beyond_the_line_the_car_runs():
    pol = Policy(N_OBS).init_random(np.random.default_rng(1))  # this random driver runs wide
    kw = dict(track="short", max_time=8.0)
    f0, info0 = run_episode(pol.theta, EpisodeConfig(**kw))
    f1, info = run_episode(pol.theta, EpisodeConfig(**kw, edge_penalty=2.0))
    assert info0["edge_excess"] == 0.0
    assert info["edge_excess"] > 0.0 and f1 == pytest.approx(f0 - 2.0 * info["edge_excess"])


def test_assisted_physics_guide_alone_drives_a_clean_lap_of_the_short_circuit():
    # zero network = no corrections: the physics guide drives on its own
    th = np.zeros(Policy(N_OBS).size)
    _, plain = run_episode(th, EpisodeConfig(track="short", laps=1, max_time=120.0))
    _, info = run_episode(th, EpisodeConfig(track="short", laps=1, max_time=120.0, assist_pace=0.85))
    assert not plain["laps"]  # without assistance, zero outputs coast to a stop
    assert len(info["laps"]) == 1 and info["laps_valid"] == [True]


def test_assist_pace_is_saved_with_the_run_and_a_fresh_assisted_driver_starts_without_corrections(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "RUNS_DIR", tmp_path)
    cfg = TrainConfig(track="short", population=2, starts=1, laps=1, assist_pace=0.85)
    train(cfg, workers=1, generations=1, log=lambda *a: None)
    assert learn.run_driver(tmp_path / "short")["assist_pace"] == 0.85
    assert all(r.assist_pace == 0.85 for r in learn.practice_runs(cfg, np.random.default_rng(0), 0))
    with pytest.raises(ValueError):  # an unassisted driver's outputs are not corrections
        train(TrainConfig(track="short", name="other", assist_pace=0.0), workers=1, generations=1,
              init_from="short", log=lambda *a: None)
    train(TrainConfig(track="short", name="faster", population=2, starts=1, laps=1, assist_pace=0.95),
          workers=1, generations=1, init_from="short", log=lambda *a: None)  # another pace: still corrections
    assert learn.run_driver(tmp_path / "faster")["assist_pace"] == 0.95


def test_unsaturate_push_brings_a_saturated_push_back_into_range():
    """A driver whose push output sits at -1 reads ~PUSH_START after the reset; the other outputs are unchanged."""
    pol = learn.Policy(learn.N_OBS, (32, 32)).init_random(np.random.default_rng(0))
    j = learn.ACTION_NAMES.index("pedal")
    th = pol.theta.copy()
    th[-learn.N_ACT + j] = -20.0  # saturated push bias
    obs = np.random.default_rng(1).standard_normal(learn.N_OBS) * 0.3
    before = learn.Policy(learn.N_OBS, (32, 32), theta=th).act(obs)
    assert before[j] < -0.999
    after = learn.Policy(learn.N_OBS, (32, 32), theta=learn.unsaturate_push(th)).act(obs)
    assert after[j] == pytest.approx(learn.PUSH_START, abs=0.15)
    assert np.allclose(np.delete(after, j), np.delete(before, j))


def test_speed_bonus_crash_pays_the_bonus_on_a_crash_too():
    info = {"progress": 1000.0, "time": 20.0, "reason": "barrier", "steer_travel": 0.0, "reversals": 0,
            "command_travel": 0.0, "pace_lag": 0.0, "edge_excess": 0.0, "violations": 0, "speed": 40.0,
            "laps": [], "laps_valid": []}
    cfg = EpisodeConfig(track="short", speed_bonus=2.0)
    plain = learn.episode_fitness(cfg, info, 1000.0)
    paid = learn.episode_fitness(dataclasses.replace(cfg, speed_bonus_crash=True), info, 1000.0)
    assert paid == pytest.approx(plain + 2.0 * 1000.0 * 50.0 / learn.SPEED_BONUS_REF)


def test_pace_selection_trades_a_lap_for_enough_pace():
    tests = [EpisodeConfig(track="short"), EpisodeConfig(track="test")]
    T = [learn._lap_model_time("short"), learn._lap_model_time("test")]
    L = [learn._track("short").length, learn._track("test").length]
    safe = [_info([T[0] / 0.85] * 3, 3 * L[0]), _info([T[1] / 0.85] * 3, 3 * L[1])]  # 85 % pace, all 6 laps
    fast = [_info([T[0] / 0.95] * 3, 3 * L[0]), _info([T[1] / 0.95] * 2, 2 * L[1])]  # 95 %, one lap short
    a, b = learn.pace_selection_score(safe, tests, 3), learn.pace_selection_score(fast, tests, 3)
    assert a == pytest.approx(6.0 + learn.PACE_LAPS_PER_PCT * 85.0, abs=0.05)
    assert b > a  # 10 % faster pays for the lap (2 % would tie)
    assert learn.selection_score(safe, tests, 3) > learn.selection_score(fast, tests, 3)  # select="laps" would not


def test_fixed_corner_pace_slows_only_the_corner_regions():
    """fixed_corner_pace: the guide's speed factor is the fixed share in corner regions and 1 on straights,
    whatever the network's push says; it is saved and read back as a driver setting."""
    track = learn._track("short")
    car = learn.make_car(track, EpisodeConfig(track="short"))
    learn.set_driver(car, dict(learn.DRIVER_SETTINGS, assist_pace=1.0, fixed_corner_pace=0.9))
    idx = np.arange(len(track.s))
    reg = learn.corner_regions(track, learn.car_guidance(car, track)["v"])
    scale = learn._fixed_corner_scale(car, track, idx)
    assert (reg >= 0).any() and (reg < 0).any()
    assert np.all(scale[reg >= 0] == 0.9) and np.all(scale[reg < 0] == 1.0)
    with pytest.raises(ValueError):  # not both ways of setting the corner pace
        learn._checked_config(learn.TrainConfig(track="short", assist_pace=1.0, corner_pace=True,
                                                fixed_corner_pace=0.9), None)


def test_fast_corner_pace_sets_only_the_fast_corners():
    """fast_corner_pace: corners whose lap-model apex is above FAST_CORNER_KMH get that share, the slower corners
    keep fixed_corner_pace, the straights 1; it needs fixed_corner_pace and is a saved driver setting."""
    track = learn._track("monza")
    car = learn.make_car(track, EpisodeConfig(track="monza"))
    learn.set_driver(car, dict(learn.DRIVER_SETTINGS, assist_pace=1.0, fixed_corner_pace=0.88, fast_corner_pace=0.85))
    v = learn.car_guidance(car, track)["v"]
    reg = learn.corner_regions(track, v)
    fast = learn.corner_apex(track, v) > learn.FAST_CORNER_KMH / 3.6
    assert fast.any() and not fast.all()  # Monza has both (Lesmo/Parabolica vs the chicanes)
    scale = learn._fixed_corner_scale(car, track, np.arange(len(track.s)))
    in_fast = (reg >= 0) & fast[np.maximum(reg, 0)]
    assert np.all(scale[in_fast] == 0.85)
    assert np.all(scale[(reg >= 0) & ~in_fast] == 0.88) and np.all(scale[reg < 0] == 1.0)
    assert "fast_corner_pace" in learn.DRIVER_SETTINGS
    with pytest.raises(ValueError):  # only together with a fixed corner pace
        learn._checked_config(learn.TrainConfig(track="monza", assist_pace=1.0, fast_corner_pace=0.85), None)


def test_corner_apex_with_a_region_covered_by_the_next():
    """On mixed:103 two corner regions are covered completely by the next one (the later region wins): their apex is
    inf (never looked up), every region that has samples gets the slowest lap-model speed in it."""
    track = learn._track("mixed:103")
    car = learn.make_car(track, EpisodeConfig(track="mixed:103"))
    v = learn.car_guidance(car, track)["v"]
    reg, apex = learn.corner_regions(track, v), learn.corner_apex(track, v)
    used = np.unique(reg[reg >= 0])
    assert np.isinf(apex).sum() == len(apex) - len(used) > 0
    assert all(apex[k] == v[reg == k].min() for k in used)


def test_lr_and_sigma_reach_the_training_config(monkeypatch):
    """--lr / --sigma end up in the TrainConfig that train() gets; lr 0 (frozen) is fine, sigma 0 is refused."""
    seen = {}
    monkeypatch.setattr(learn, "train", lambda cfg, **kw: seen.setdefault("cfg", cfg))
    learn.main(["train", "--track", "short", "--lr", "0.01", "--sigma", "0.02", "--generations", "1"])
    assert (seen["cfg"].lr, seen["cfg"].sigma) == (0.01, 0.02)
    learn._checked_config(learn.TrainConfig(track="short", lr=0.0), None)
    with pytest.raises(ValueError, match="sigma > 0"):
        learn._checked_config(learn.TrainConfig(track="short", sigma=0.0), None)
