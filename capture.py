"""Capture example views using a local app and disposable browser profile."""
from pathlib import Path
import socket
import time
from playwright.sync_api import sync_playwright

port = 8047
url = f"http://127.0.0.1:{port}"
for _ in range(150):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=.5):
            break
    except OSError:
        time.sleep(.2)
else:
    raise SystemExit("Application did not start")

Path("screenshots").mkdir(exist_ok=True)
with sync_playwright() as api:
    browser = api.chromium.launch(channel="chrome")
    for label, width, height in [("desktop", 1400, 960), ("mobile", 390, 844)]:
        page = browser.new_page(viewport={"width": width, "height": height}, has_touch=label=="mobile")
        page.set_default_timeout(15000)
        page.on("dialog", lambda dialog: dialog.accept())
        page.goto(url, wait_until="domcontentloaded")
        page.get_by_text("Generate itinerary", exact=True).first.wait_for()
        page.get_by_placeholder("e.g. Goa",exact=False).fill("Goa")
        page.wait_for_timeout(500)
        page.screenshot(path=f"screenshots/{label}.png", full_page=True, animations="disabled")
        page.close()
    browser.close()
