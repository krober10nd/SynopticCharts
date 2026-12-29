"""The scoring of severe storms must recover a chance that was planted, and read reports as its rules say."""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
import severe as scoring  # noqa: E402

REPORTS = """VALID,VALID2,LAT,LON,MAG,WFO,TYPECODE,TYPETEXT,CITY,COUNTY,STATE,SOURCE,REMARK
202405062310,2024/05/06 23:10,35.20,-97.40,None,OUN,T,TORNADO,A,B,OK,Trained Spotter,"with, a comma"
202405062310,2024/05/06 23:10,35.20,-97.40,None,OUN,T,TORNADO,A,B,OK,Trained Spotter,sent again
202405062330,2024/05/06 23:30,36.00,-97.00,0.75,OUN,H,HAIL,A,B,OK,Public,too small
202405062335,2024/05/06 23:35,36.00,-97.00,1.00,OUN,H,HAIL,A,B,OK,Public,
202405062340,2024/05/06 23:40,36.10,-97.00,50,OUN,G,TSTM WND GST,A,B,OK,Mesonet,mph and too weak
202405062345,2024/05/06 23:45,36.20,-97.00,58,OUN,G,TSTM WND GST,A,B,OK,Mesonet,
202405062350,2024/05/06 23:50,36.30,-97.00,3.1,OUN,R,HEAVY RAIN,A,B,OK,Mesonet,
"""


def test_only_severe_reports_count_and_once():
    assert [r[0][11:16] for r in scoring.read_reports(REPORTS)] == ["23:10", "23:35", "23:45"]


def test_near_in_space_and_time():
    found = [(datetime(2024, 5, 6, 23, 10), 35.2, -97.1)]
    at = scoring.PLACES.index((35.0, -97.0)), scoring.PLACES.index((36.0, -97.0))
    seen = scoring.happened(found, datetime(2024, 5, 6, 22, 30), datetime(2024, 5, 7, 1, 30))
    assert seen[at[0]] and not seen[at[1]]
    assert not scoring.happened(found, datetime(2024, 5, 7, 1, 30), datetime(2024, 5, 7, 4, 30)).any()


def test_a_planted_chance_is_found():
    rng = np.random.default_rng(3)
    x, true = rng.normal(size=(60000, 4)), np.array([-3.0, 1.0, 0.5, -0.7, 0.0])
    y = (rng.random(60000) < scoring.chance(true, x)).astype(float)
    np.testing.assert_allclose(scoring.fit(x, y), true, atol=0.08)


def test_the_whole_score_runs_and_sees_skill(tmp_path, capsys, monkeypatch):
    """Storms are reported exactly where the planted ingredients are."""
    monkeypatch.setattr(scoring, "PLACES", scoring.PLACES[::13])
    rng, rows, found = np.random.default_rng(5), [], []
    for year in (2023, 2025):
        for k in range(40):
            day = datetime(year, 5, 1) + timedelta(days=3 * k)
            strong = rng.random(len(scoring.PLACES)) < 0.1
            values = np.zeros((4, strong.size, len(scoring.NUMBERS)))
            values[:, :, 0] = np.where(strong, 1500, 50) * rng.uniform(0.8, 1.2, strong.size)
            values[:, :, 1] = 1000
            values[:, ::17] = np.nan  # over water
            rows.append([f"{day:%Y-%m-%d}", 1, "", json.loads(json.dumps(values.tolist()))])
            found += [[(day + timedelta(hours=21)).isoformat(), *scoring.PLACES[p]] for p in np.flatnonzero(strong & (rng.random(strong.size) < 0.7))]
    monkeypatch.setattr(scoring, "AHEAD", {1: scoring.AHEAD[1]})
    (tmp_path / "severe-00.json").write_text(json.dumps(rows))
    (tmp_path / "reports.json").write_text(json.dumps(found))
    scoring.score(str(tmp_path))
    text = capsys.readouterr().out
    assert "40 days" in text
    skill = float(text.split("Brier skill over usual rate: ")[1].split(" ")[0])
    assert skill > 0.4
