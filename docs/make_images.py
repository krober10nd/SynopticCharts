"""Remake the README's pictures of the app, from real forecasts of past dates.

Needs `pip install playwright` and Google Chrome. Downloads about 1 GB, most of it for the maps.

    python docs/make_images.py docs/images                 # all of them
    python docs/make_images.py docs/images radar tropics   # or some: maps, radar, tropics

``.github/workflows/images.yml`` does the same on GitHub, when started by hand.
"""

import io
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from synoptic_charts import app
from synoptic_charts.config import Config

CYCLE = datetime(2026, 12, 22)
LEAD = 60
PLACE = "Montauk"
QUESTION = "What's driving the uncertainty in 925 mb wind near Montauk at 48 hours?"
# The radar pictures: time (UTC), place, minutes ahead, whether at the ground, file.
RADAR = ((datetime(2026, 12, 25, 2, 54), "Glen Cove", 180, False, "radar.jpg"),
         (datetime(2025, 2, 6, 9, 54), "Harrisburg", 0, True, "ground.jpg"))
STORM, STORM_TIME, STORM_LEAD = "AL052025", datetime(2025, 8, 16, 22), 48  # Erin
PORT = 8790
ADDRESS = f"http://127.0.0.1:{PORT}"


def progress() -> dict:
    return json.load(urlopen(ADDRESS + "/api/progress"))


def wait_for(ready, minutes: float = 20) -> None:
    end = time.time() + 60 * minutes
    while not ready():
        if time.time() > end:
            raise TimeoutError(progress()["messages"])
        time.sleep(1)


def open_app(p, width: int = 1360, height: int = 930):
    page = p.chromium.launch(channel="chrome").new_page(viewport={"width": width, "height": height}, device_scale_factor=1.5, timezone_id="America/New_York")
    page.set_default_timeout(1_200_000)
    # Official warnings are those of today, not of the date pictured.
    page.route("**/official*", lambda route: route.abort())
    return page


def hide_warnings(page) -> None:
    page.add_style_tag(content="#official { display:none !important; }")


def hide_preparing(page) -> None:
    """The bar for maps prepared ahead, when none are."""
    page.add_style_tag(content="#ahead { display:none !important; } #place { outline:none !important; }")


def shoot(page, path: Path) -> None:
    page.mouse.move(5, 5)
    page.wait_for_timeout(1500)
    image = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
    image.save(path, **({"quality": 85, "optimize": True} if path.suffix == ".jpg" else {"optimize": True}))
    print("Saved", path.name, flush=True)


def find_place(page, name: str) -> None:
    page.fill("#place", name)
    page.locator("#found li").first.click()


def capture_maps(folder: Path) -> None:
    from playwright.sync_api import sync_playwright

    begun = time.time()
    times = lambda: progress()["times"].get(f"gfs-{CYCLE:%Y%m%d%H}", {})  # noqa: E731
    wait_for(lambda: "ready" in times().values())
    print(f"First time ready after {time.time() - begun:.0f} s", flush=True)
    wait_for(lambda: times() and set(times().values()) == {"ready"})
    print(f"All {len(times())} times of the run ready after {time.time() - begun:.0f} s", flush=True)

    with sync_playwright() as p:
        page = open_app(p, height=1040)

        def go(lead):
            page.evaluate("h => go(times().indexOf(h))", lead)

        page.goto(ADDRESS)
        hide_warnings(page)
        page.wait_for_function("typeof options === 'object' && status.stages.length")
        frame = next(f for f in page.frames if f.url.endswith("/view"))
        tab = lambda title: frame.locator("#tabs button", has_text=title).click()  # noqa: E731
        go(LEAD)
        tab("Rising and sinking")
        frame.locator("#reminder summary").click()
        shoot(page, folder / "maps.png")
        print("Rising and sinking |", frame.locator("#examples").inner_text().replace("\n", " "), flush=True)

        find_place(page, PLACE)
        tab("Wind mixing")
        frame.locator("#reminder summary").click()
        page.set_viewport_size({"width": 1360, "height": 1075})
        frame.evaluate("window.scrollTo(0, 0)")
        shoot(page, folder / "place.png")
        print("Wind mixing |", frame.locator("#profile").inner_text().replace("\n", " "), flush=True)

        page.click("#clear")
        tab("Surface")
        page.set_viewport_size({"width": 1280, "height": 930})
        page.wait_for_timeout(4000)
        frames = []
        for lead in range(24, 85, 3):
            go(lead)
            page.wait_for_timeout(250)
            frames.append(Image.open(io.BytesIO(page.screenshot(scale="css"))).convert("RGB"))
        palette = frames[len(frames) // 2].quantize(200, dither=Image.Dither.NONE)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
        frames[0].save(folder / "time.gif", save_all=True, append_images=frames[1:], duration=[260] * (len(frames) - 1) + [1500],
                       loop=0, optimize=True)

        page.set_viewport_size({"width": 1360, "height": 860})
        asked = time.time()
        page.click("#ask")
        page.wait_for_function("document.querySelector('#askframe').hidden === false")
        print(f"Ask ready after {time.time() - asked:.0f} s", flush=True)
        frame = next(f for f in page.frames if "/page/ask" in f.url)
        frame.locator("#question").fill(QUESTION)
        frame.locator("#form button").click()
        frame.wait_for_selector("button.time")
        # Bring the question to the top of the conversation.
        frame.evaluate("""() => {
          const log = document.querySelector("#log"), asked = log.querySelector(".asked");
          log.scrollTop += asked.getBoundingClientRect().top - log.getBoundingClientRect().top;
        }""")
        shoot(page, folder / "ask.png")
        print("Ask |", frame.locator("#log").inner_text().replace("\n", " "), flush=True)


def show_past(name: str, path: Path) -> None:
    """Have the app take this as its newest radar or cyclones, just made."""
    desk = {"radar": app.RadarDesk, "tropics": app.TropicsDesk}[name]
    made = datetime.strptime(path.name[: -len(desk.SUFFIX)].split("-")[1], desk.STAMP)
    desk.newest = lambda self: path
    desk.look = lambda self, now=None: {"key": self.key(path), "age": 4, "working": False, "seconds": 0, "message": ""}
    print(name, "shown as of", made, flush=True)


def capture_radar(folder: Path) -> None:
    from playwright.sync_api import sync_playwright

    from synoptic_charts import radar

    config = Config()
    for when, place, minutes, ground, name in RADAR:
        kept = config.cache_dir / "radar"
        kept.mkdir(parents=True, exist_ok=True)
        scene = radar.make_scene(kept, config, when, archived=True)
        path = kept / f"radar-{scene.time:{app.RadarDesk.STAMP}}.npz"
        radar.save_scene(scene, path)
        show_past("radar", path)
        with sync_playwright() as p:
            page = open_app(p, 1300, 1000)
            page.clock.set_fixed_time(when.replace(tzinfo=timezone.utc))
            page.goto(ADDRESS)
            page.wait_for_function("typeof options === 'object'")
            hide_preparing(page)
            page.click("#radar")
            find_place(page, place)
            page.wait_for_function("!document.querySelector('#radarframe').hidden")
            frame = next(f for f in page.frames if f.url.endswith("/radar"))
            page.wait_for_timeout(4000)
            if ground:
                frame.locator("#kinds button", has_text="At the ground").click()
            frame.evaluate("""m => { const step = document.querySelector("#step");
              step.value = data.frames.findIndex(f => f.minutes === m); step.dispatchEvent(new Event("input")); }""", minutes)
            shoot(page, folder / name)
            print(name, "|", frame.locator("#shown").inner_text().replace("\n", " ")[:3000], flush=True)


def capture_tropics(folder: Path) -> None:
    from playwright.sync_api import sync_playwright

    from synoptic_charts.tropics import scene

    config = Config()
    path = config.cache_dir / "tropics" / f"tropics-{STORM_TIME:{app.TropicsDesk.STAMP}}{app.TropicsDesk.SUFFIX}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        scene.save_scenes(scene.make_scenes(config, STORM_TIME, STORM), path)
    show_past("tropics", path)
    with sync_playwright() as p:
        page = open_app(p, 1300, 1000)
        page.clock.set_fixed_time(STORM_TIME.replace(tzinfo=timezone.utc))
        page.goto(ADDRESS)
        page.wait_for_function("typeof options === 'object'")
        hide_preparing(page)
        page.click("#tropics")
        page.wait_for_function("!document.querySelector('#tropicsframe').hidden")
        frame = next(f for f in page.frames if f.url.endswith("/tropics"))
        page.wait_for_timeout(4000)
        frame.evaluate("""h => { const step = document.querySelector("#step");
          step.value = hours.findIndex(x => x >= storm.start + h - 0.01); step.dispatchEvent(new Event("input")); }""", STORM_LEAD)
        shoot(page, folder / "tropics.jpg")
        print("tropics.jpg |", frame.locator("#shown").inner_text().replace("\n", " ")[:3000], flush=True)


CAPTURES = {"maps": capture_maps, "radar": capture_radar, "tropics": capture_tropics}


def main(folder: Path, parts) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    # Offer the run pictured as if it were the latest.
    app.recent_cycles = lambda model, now, count=8: [CYCLE - timedelta(hours=6 * i) for i in range(count)]
    if "maps" not in parts:
        app.Library.plan = lambda self, now: None  # nothing to prepare ahead
    threading.Thread(target=app.run, args=(PORT, False), daemon=True).start()
    code = 0
    for part in parts:
        try:
            CAPTURES[part](folder)
        except Exception:
            traceback.print_exc()
            code = 1
    sys.stdout.flush()
    os._exit(code)  # without waiting for the earlier runs


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:] or list(CAPTURES))
