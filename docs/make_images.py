"""Remake the README's pictures from a real forecast.

Needs `pip install playwright` and Google Chrome. Downloads about 1 GB.

    python docs/make_images.py docs/images
"""

import io
import json
import os
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from synoptic_charts import app

CYCLE = datetime(2026, 12, 22)
LEAD = 60
PLACE = "Montauk"
QUESTION = "What's driving the uncertainty in 925 mb wind near Montauk at 48 hours?"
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


def capture(folder: Path) -> None:
    from playwright.sync_api import sync_playwright

    begun = time.time()
    times = lambda: progress()["times"].get(f"gfs-{CYCLE:%Y%m%d%H}", {})  # noqa: E731
    wait_for(lambda: "ready" in times().values())
    print(f"First time ready after {time.time() - begun:.0f} s", flush=True)
    wait_for(lambda: times() and set(times().values()) == {"ready"})
    print(f"All {len(times())} times of the run ready after {time.time() - begun:.0f} s", flush=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1360, "height": 930}, device_scale_factor=1.5, timezone_id="America/New_York")
        page.set_default_timeout(1_200_000)

        def shoot(name):
            page.mouse.move(5, 5)
            page.wait_for_timeout(1500)
            Image.open(io.BytesIO(page.screenshot())).convert("RGB").save(folder / name, optimize=True)

        def go(lead):
            page.evaluate("h => go(times().indexOf(h))", lead)

        page.goto(ADDRESS)
        page.wait_for_function("typeof options === 'object' && status.stages.length")
        frame = next(f for f in page.frames if f.url.endswith("/view"))
        tab = lambda title: frame.locator("#tabs button", has_text=title).click()  # noqa: E731
        go(LEAD)
        tab("Rising and sinking")
        frame.locator("summary").click()
        shoot("maps.png")
        print("Rising and sinking |", frame.locator("#examples").inner_text().replace("\n", " "), flush=True)

        page.fill("#place", PLACE)
        page.locator("#found li").first.click()
        tab("Wind mixing")
        frame.locator("summary").click()
        page.set_viewport_size({"width": 1360, "height": 1010})
        frame.evaluate("window.scrollTo(0, 0)")
        shoot("place.png")
        print("Wind mixing |", frame.locator("#profile").inner_text().replace("\n", " "), flush=True)

        page.click("#clear")
        tab("Surface")
        page.set_viewport_size({"width": 1100, "height": 760})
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
        shoot("ask.png")
        print("Ask |", frame.locator("#log").inner_text().replace("\n", " "), flush=True)
        browser.close()


def main(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    # Offer the run pictured as if it were the latest.
    app.recent_cycles = lambda model, now, count=8: [CYCLE - timedelta(hours=6 * i) for i in range(count)]
    threading.Thread(target=app.run, args=(PORT, False), daemon=True).start()
    capture(folder)
    os._exit(0)  # without waiting for the earlier runs


if __name__ == "__main__":
    main(Path(sys.argv[1]))
