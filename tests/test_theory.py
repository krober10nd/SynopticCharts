"""The documents behind "Remind me" must be there, up to date, and say what the app computes."""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from synoptic_charts import theory
from synoptic_charts.dynamics import ascent_forcing, layer_q_vectors, planetary_forcing
from synoptic_charts.explain import SPECS
from synoptic_charts.viewer import write_page
from test_app import server  # noqa: F401
from test_explain import page_data, with_mixing

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location("make_theory", ROOT / "docs" / "make_theory.py")
make = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make)
QUOTED = make.quoted()


def test_every_map_has_a_document():
    assert set(theory.keys()) == {"surface", "mixing", "severe"} | {s.key for s in SPECS} == set(make.KEYS)


@pytest.mark.parametrize("key", make.KEYS)
def test_page_is_built_from_the_present_text(key):
    built = re.search(r'<meta name="source" content="(\w+)">', theory.page(key))[1]
    assert built == make.fingerprint(key), "run python docs/make_theory.py"


@pytest.mark.parametrize("key", make.KEYS)
def test_document_is_complete(key):
    text = theory.page(key)
    for part in ("What the chart is for", "Symbols", "example", "What the app computes", "Reading the map", "Where it fails", "Further reading"):
        assert re.search(rf"<h2[^>]*>[^<]*{part}|<strong>Example", text), part
    assert text.count("<math") > 15 and "<svg" in text
    # Nothing is fetched, and no equation was left as source.
    # Kept out of the assertion, as pytest is very slow to explain a long text.
    found = re.search(r"<script|https?://|\$|\\[a-z]+", text)
    assert not found, found[0]
    for other in re.findall(r'<a href="([a-z_]+)">', text):
        assert other in theory.keys()
    left = re.search(r'<a href="[a-z_]+">', theory.page(key, alone=True))
    assert left is None


@pytest.mark.parametrize("key", make.KEYS)
def test_numbers_in_the_text_are_what_the_app_computes(key):
    text = (make.SOURCE / f"{key}.md").read_text(encoding="utf-8")
    for words in QUOTED[key]:
        assert words in text, words


@pytest.mark.parametrize("key", make.KEYS)
def test_the_markdown_reads_without_latex(key):
    """Many viewers, the GitHub phone app among them, show LaTeX as code. None may be left."""
    text = (make.READING / f"{key}.md").read_text(encoding="utf-8")
    assert make.fingerprint(key) in text.split("\n", 1)[0], "run python docs/make_theory.py"
    left = re.search(r"\$|```|\\[A-Za-z]+|[_^]\{", text)
    assert left is None, text[max(0, left.start() - 40) : left.end() + 40]
    pictures = re.findall(r"^!\[(.+)\]\((images/[\w/.-]+)\)$", text, re.M)
    source = (make.SOURCE / f"{key}.md").read_text(encoding="utf-8")
    assert len(pictures) == 1 + len(make.DISPLAY.findall(source)) == text.count("![")
    assert all((make.READING / path).exists() for _, path in pictures)
    drawn = {p.name for p in (make.IMAGES / "equations").glob(f"{key}-*.svg")}
    assert drawn == {Path(path).name for _, path in pictures if "equations" in path}
    for path in drawn:
        svg = (make.IMAGES / "equations" / path).read_text(encoding="utf-8")
        assert float(re.search(r'width="([\d.]+)', svg)[1]) <= make.WIDEST * make.SCALE + 1
    for other in re.findall(r"\]\(([a-z_]+)\.md\)", text):
        assert other in make.KEYS


@pytest.mark.parametrize("added", [0, 15])
def test_the_formulas_of_the_wave_match_the_app(added):
    wave = make.Wave(added)
    grid, x, below, above = wave.grid()
    row, inner = np.argmin(abs(grid.lat - 45)), slice(3, -3)
    app = ascent_forcing(grid, below, above, 850, 500)
    ours = wave.closed(x)
    pairs = [(app.terms["Vorticity advection"], ours["vorticity"]), (app.terms["Temperature advection"], ours["temperature"]),
             (app.total, ours["q"] + ours["planetary"]), (layer_q_vectors(grid, below, above, 850, 500).total, ours["q"]),
             (planetary_forcing(grid, below, above, 850, 500), ours["planetary"])]
    for computed, formula in pairs:
        # The formula has a flat Earth and one value of f, which leaves a few percent whatever the grid spacing.
        np.testing.assert_allclose(computed[row, inner], formula[inner], atol=0.08 * abs(formula).max())
    np.testing.assert_allclose(ours["vorticity"] + ours["temperature"], ours["q"] + ours["planetary"], atol=1e-30)


def test_the_app_serves_each_document(server):  # noqa: F811
    for key in theory.keys():
        status, body = server("GET", f"/theory/{key}")
        assert status == 200 and body.decode() == theory.page(key)
    for bad in ("nothing", "", "../app", "__init__"):
        assert server("GET", f"/theory/{bad}")[0] == 404


def test_a_page_on_its_own_carries_its_documents(tmp_path):
    path = tmp_path / "page.html"
    write_page(with_mixing(), path)
    text, page = page_data(path)
    assert set(page["theory"]) == set(page["panels"])
    assert 'id="more"' in text and all("<math" in t for t in page["theory"].values())
