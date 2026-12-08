"""The harder validation set (train --validation hard): held out from training and from the other test sets."""
import pytest

from carsim import learn
from carsim.circuits import get_track
from carsim.f1_calendar import is_calendar

STANDARD = learn.TrainConfig.validation + ("power:0", "power:1", "mixed:0", "mixed:1", "mixed:2", "street:0", "street:1")
UNSEEN = tuple(f"mixed:{i}" for i in range(100, 106)) + tuple(f"street:{i}" for i in range(100, 103))


def test_hard_set_is_held_out_from_everything_else():
    """12 distinct circuits (36 laps, as the standard set), none trained on (training seeds are >= 1000), none in
    the standard validation set, the unseen test set or the F1 calendar."""
    hard = learn.HARD_VALIDATION
    assert len(set(hard)) == len(hard) == 12
    assert not set(hard) & set(STANDARD) and not set(hard) & set(UNSEEN)
    assert not any(is_calendar(n) for n in hard)
    assert all(int(n.split(":")[1]) < 1000 for n in hard)
    assert {n.split(":")[0] for n in hard} == {"power", "mixed", "street"}


@pytest.mark.parametrize("name", learn.HARD_VALIDATION)
def test_hard_set_circuits_build(name):
    assert get_track(name).length > 1000.0


def test_validation_flag_reaches_the_training_config(monkeypatch):
    """--validation hard picks the hard set; the default keeps the standard one (older runs stay comparable);
    named training circuits refuse it (they are tested on themselves)."""
    seen = []
    monkeypatch.setattr(learn, "train", lambda cfg, **kw: seen.append(cfg))
    learn.main(["train", "--track", "random", "--generations", "1", "--validation", "hard"])
    learn.main(["train", "--track", "random", "--generations", "1"])
    assert seen[0].validation == learn.HARD_VALIDATION
    assert seen[1].validation == learn.TrainConfig.validation
    assert [c.track for c in learn.test_configs(seen[0])] == list(learn.HARD_VALIDATION)
    with pytest.raises(SystemExit):
        learn.main(["train", "--track", "short", "--generations", "1", "--validation", "hard"])
