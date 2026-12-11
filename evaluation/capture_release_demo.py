"""Capture a real local Streamlit run using Playwright and a licensed clip."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--port", type=int, default=8518)
    parser.add_argument("--equipment", type=Path)
    parser.add_argument("--equipment-size", type=int, default=320)
    parser.add_argument("--profile", type=Path, help="Frozen validation threshold JSON")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = f"http://127.0.0.1:{args.port}"
    env = {**os.environ}
    if args.equipment:
        env.update(FITVISION_EQUIPMENT_MODEL=str(args.equipment.resolve()),
                   FITVISION_EQUIPMENT_SIZE=str(args.equipment_size))
    if args.profile:
        env["FITVISION_EQUIPMENT_SELECTION"] = str(args.profile.resolve())
        from fitvision.equipment.sources import read_json

        selection = read_json(args.profile)
        env["FITVISION_EQUIPMENT_BACKEND"] = selection["backend"]
        env["FITVISION_EQUIPMENT_THREADS"] = str(selection["threads"])
    with TemporaryFile() as log:
        server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
                                   "--server.headless=true", f"--server.port={args.port}",
                                   "--server.address=127.0.0.1"], stdout=log, stderr=log, env=env)
        try:
            deadline = monotonic() + 30
            while True:
                try:
                    with urlopen(f"{base}/_stcore/health", timeout=2) as response:
                        if response.read() == b"ok":
                            break
                except URLError:
                    if server.poll() is not None or monotonic() > deadline:
                        raise
                sleep(.3)
            with sync_playwright() as playwright:
                options = {"executable_path": str(args.browser)} if args.browser else {}
                browser = playwright.chromium.launch(headless=True, **options)
                page = browser.new_page(viewport={"width": 1500, "height": 1080})
                page.goto(base)
                page.get_by_text("Optional vision and movement", exact=True).click()
                page.get_by_text("Movement tempo and consistency", exact=True).click()
                if args.equipment:
                    page.get_by_text("Equipment-assisted analysis", exact=True).click()
                selector = page.get_by_role("combobox").nth(2)
                selector.click()
                page.get_by_role("option", name="Overlay", exact=True).click()
                page.locator("input[type=file]").set_input_files(str(args.clip.resolve()))
                page.get_by_role("button", name="Analyze video", exact=True).click()
                page.get_by_text("Movement and vision details", exact=True).wait_for(timeout=120_000)
                video = page.locator("video")
                video.wait_for()
                page.wait_for_function("document.querySelector('video').readyState >= 2")
                video.evaluate("v => { v.currentTime = 2.0; }")
                page.wait_for_function("Math.abs(document.querySelector('video').currentTime - 2.0) < .2 && !document.querySelector('video').seeking")
                page.locator('[data-testid="stVegaLiteChart"] canvas, [data-testid="stVegaLiteChart"] svg').first.wait_for()
                page.screenshot(path=str(args.output / "workout-vision.png"))
                page.get_by_text("Movement and vision details", exact=True).scroll_into_view_if_needed()
                page.locator('[data-testid="stDataFrame"] canvas').first.wait_for()
                page.screenshot(path=str(args.output / "movement-report.png"))
                browser.close()
        except BaseException:
            log.seek(0)
            print(log.read().decode(errors="replace")[-3000:], file=sys.stderr)
            raise
        finally:
            if server.poll() is None:
                server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    main()
