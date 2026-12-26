"""The survey's planets share one set of cloud priors, and tools/submit.py stops a launch when one spec differs."""

import runpy
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_submit_refuses_a_survey_launch_when_one_planet_has_other_cloud_priors(tmp_path, monkeypatch, capsys):
    submit = runpy.run_path(str(REPO / "tools" / "submit.py"))
    shipped, main = submit["SURVEY_SPECS"], submit["main"]
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("PBS_GROUP", "g0")
    # a finished run copied into output/ names its job, and only the NAS has qstat
    monkeypatch.setitem(main.__globals__, "_last_active_job", lambda _jobs_txt: None)
    assert len(list(shipped.glob("*.yaml"))) == 15
    main([str(shipped / "hatp26b_all.yaml"), "--dry-run"])
    assert "hatp26b_all" in capsys.readouterr().out

    for name, old, new in (
        ("wasp96b_all.yaml", "prior_cloud_alpha: [0.0, 12.0]", "prior_cloud_alpha: [0.0, 6.0]"),
        ("wasp39b_all.yaml", "prior_log10r_mie: [-3.0, 1.0]", "prior_log10r_mie: [-2.0, 1.0]"),
    ):
        folder = tmp_path / name
        shutil.copytree(shipped, folder)
        text = (folder / name).read_text()
        assert text.count(old) == 1
        (folder / name).write_text(text.replace(old, new))
        monkeypatch.setitem(main.__globals__, "SURVEY_SPECS", folder)
        with pytest.raises(SystemExit, match=rf"{name}: {old.split(':')[0]} "):
            main([str(folder / "hatp26b_all.yaml"), "--dry-run"])  # another planet's launch
