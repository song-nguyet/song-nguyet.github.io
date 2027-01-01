#!/usr/bin/env python3
"""Real Chromium smoke test for the bilingual Academy and offline PWA cache."""
from __future__ import annotations

import functools
import http.server
import json
import pathlib
import re
import threading
import time

from playwright.sync_api import expect, sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[2]

REQUIRED_CACHE_PATHS = {
    "/",
    "/index.html",
    "/manifest.webmanifest",
    "/icon.svg",
    "/academy/",
    "/academy/index.html",
    "/academy/app.mjs",
    "/academy/content.mjs",
    "/academy/runtime.mjs",
    "/academy/experiments.mjs",
    "/academy/styles.css",
    "/academy/lab.html",
    "/academy/manifest.webmanifest",
    "/academy/icon-192.png",
    "/academy/icon-512.png",
    "/academy/appendix.html",
    "/academy/appendix.mjs",
    "/academy/reference.html",
    "/academy/reference.mjs",
    "/academy/claims-data.mjs",
}


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".webmanifest": "application/manifest+json",
        ".wasm": "application/wasm",
        ".svg": "image/svg+xml",
    }

    def log_message(self, format, *args):  # noqa: A002
        return


def start_server():
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0),
        functools.partial(QuietHandler, directory=str(ROOT)),
    )
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def wait_for_cache(page, timeout=30):
    deadline = time.monotonic() + timeout
    last = set()
    while time.monotonic() < deadline:
        cached = page.evaluate(
            """async () => {
              const paths = [];
              for (const name of await caches.keys()) {
                const cache = await caches.open(name);
                for (const request of await cache.keys()) {
                  paths.push(new URL(request.url).pathname);
                }
              }
              return paths;
            }"""
        )
        last = set(cached)
        if REQUIRED_CACHE_PATHS <= last:
            return
        time.sleep(0.25)
    missing = sorted(REQUIRED_CACHE_PATHS - last)
    raise AssertionError(f"service worker cache is incomplete; missing {missing}")


def assert_hash(page, expected):
    page.wait_for_function(
        "expected => window.location.hash === expected", arg=expected
    )


def main():
    server, base = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                context = browser.new_context(viewport={"width": 1280, "height": 1000})
                page = context.new_page()
                page.set_default_timeout(15000)

                # Direct Academy first visit online: Academy must register the root
                # service worker, expose its own install manifest, and precache everything.
                page.goto(base + "/academy/", wait_until="load")
                expect(page).to_have_title(re.compile(r"^Neuralese Academy"))
                expect(page.locator('link[rel="manifest"]')).to_have_attribute(
                    "href", "./manifest.webmanifest"
                )
                manifest = page.evaluate(
                    "async () => (await fetch('./manifest.webmanifest')).json()"
                )
                assert manifest["name"] == "Neuralese Academy", manifest
                assert manifest["start_url"] == "./", manifest
                assert manifest["scope"] == "./", manifest
                for size in ("192x192", "512x512"):
                    assert any(
                        icon.get("sizes") == size and icon.get("type") == "image/png"
                        for icon in manifest["icons"]
                    ), manifest["icons"]
                assert any(
                    "maskable" in icon.get("purpose", "") for icon in manifest["icons"]
                ), manifest["icons"]
                page.evaluate("async () => { await navigator.serviceWorker.ready; }")
                page.wait_for_function(
                    "() => navigator.serviceWorker.controller !== null"
                )
                wait_for_cache(page)

                # Everything after this point must work from the PWA cache with network off.
                page_errors = []
                page.on("pageerror", lambda error: page_errors.append(str(error)))
                context.set_offline(True)
                page.reload(wait_until="load")
                expect(page).to_have_title(re.compile(r"^Neuralese Academy"))
                expect(page.locator("[data-lesson-title]")).to_have_text("Trạng thái vectơ")
                expect(page.locator("#academy-nav a").nth(1)).to_have_attribute(
                    "aria-disabled", "true"
                )

                # Language selection and keyboard activation.
                page.locator('input[name="language"][value="en"]').check()
                expect(page.locator("html")).to_have_attribute("lang", "en")
                expect(page.locator("[data-lesson-title]")).to_have_text("Vector states")
                page.locator("#academy-start").focus()
                page.keyboard.press("Enter")
                assert_hash(page, "#lesson/vectors")

                # 1. Vector experiment.
                page.locator("#vector-x").fill("4")
                expect(page.locator("#academy-progress")).to_contain_text("1 / 7 lessons")
                expect(page.locator("[data-check-status]")).to_contain_text(
                    "This lesson is complete."
                )
                page.locator('#academy-next [data-action="next"]').click()
                assert_hash(page, "#lesson/relay")

                # 2. Relay: raw and simulated learned paths.
                expect(page.locator("[data-lesson-title]")).to_have_text("Latent relay")
                relay_boxes = page.locator('#academy-experiment input[type="checkbox"]')
                expect(relay_boxes).to_have_count(3)
                relay_boxes.nth(0).check()
                relay_boxes.nth(2).check()
                expect(page.locator("#academy-progress")).to_contain_text("2 / 7 lessons")
                page.locator('#academy-next [data-action="next"]').click()
                assert_hash(page, "#lesson/wire")

                # 3. NTP wire frames: tamper + both verification answers.
                expect(page.locator("[data-lesson-title]")).to_have_text("NTP wire frames")
                page.locator('#academy-experiment input[type="checkbox"]').check()
                page.select_option("#wire-before", "accepted")
                page.select_option("#wire-after", "rejected")
                expect(page.locator("#academy-progress")).to_contain_text("3 / 7 lessons")
                page.locator('#academy-next [data-action="next"]').click()
                assert_hash(page, "#lesson/firewall")

                # 4. Firewall: scoped conclusion and explicit 8-bit disclaimer.
                expect(page.locator("[data-lesson-title]")).to_have_text(
                    "The SSPJ firewall and its limits"
                )
                expect(page.locator("[data-experiment-body]")).to_contain_text(
                    "simplified 8-bit illustration"
                )
                expect(page.locator("[data-experiment-body]")).to_contain_text(
                    "not the measured 16-bit C02 probe"
                )
                page.locator(
                    'input[name="firewall-conclusion"][value="scoped-probe"]'
                ).check()
                expect(page.locator("#academy-progress")).to_contain_text("4 / 7 lessons")
                page.locator('#academy-next [data-action="next"]').click()
                assert_hash(page, "#lesson/evidence")

                # 5. Evidence card: select a card and its matching metadata.
                expect(page.locator("[data-lesson-title]")).to_have_text(
                    "Reading evidence cards"
                )
                page.select_option("#evidence-card", "0")
                page.locator('input[name="evidence-answer"]').first.check()
                expect(page.locator("#academy-progress")).to_contain_text("5 / 7 lessons")
                page.locator('#academy-next [data-action="next"]').click()
                assert_hash(page, "#lesson/depth")

                # 6. Depth: try an early and a late receiver layer.
                expect(page.locator("[data-lesson-title]")).to_have_text(
                    "Depth and layer position"
                )
                page.select_option("#depth-target", "8")
                page.select_option("#depth-target", "24")
                expect(page.locator("#academy-progress")).to_contain_text("6 / 7 lessons")
                page.locator('#academy-next [data-action="next"]').click()
                assert_hash(page, "#lesson/multislot")

                # 7. Multislot: compare K=4 and repeated K=1 at matched budget.
                expect(page.locator("[data-lesson-title]")).to_have_text(
                    "Multiple slots and matched budgets"
                )
                page.locator(
                    'input[name="multislot-mode"][value="k4"]'
                ).check()
                page.locator(
                    'input[name="multislot-mode"][value="repeat"]'
                ).check()
                expect(page.locator("#academy-progress")).to_contain_text("7 / 7 lessons")
                page.locator('#academy-next [data-action="next"]').click()
                expect(page.locator("#academy-checkpoint")).to_contain_text(
                    "All seven lessons and seven checks are complete."
                )

                # Reload persistence while offline.
                page.reload(wait_until="load")
                expect(page.locator("#academy-progress")).to_contain_text("7 / 7 lessons")
                expect(page.locator("[data-lesson-title]")).to_have_text(
                    "Multiple slots and matched budgets"
                )

                # Export complete progress as JSON (download + copyable textarea).
                page.locator("#academy-export").click()
                expect(page.locator("#academy-transfer-panel")).to_be_visible()
                exported_json = page.locator("#academy-transfer-json").input_value()
                exported = json.loads(exported_json)
                assert exported["format"] == "neuralese-academy-progress", exported
                assert exported["version"] == 1, exported
                assert exported["progress"]["language"] == "en", exported
                assert len(exported["progress"]["completedLessons"]) == 7, exported
                with page.expect_download() as download_info:
                    page.locator("#academy-download").click()
                download = download_info.value
                assert download.suggested_filename == "neuralese-academy-progress.json", download.suggested_filename
                assert pathlib.Path(download.path()).read_text(encoding="utf-8") == exported_json
                page.locator("#academy-close-transfer").click()
                expect(page.locator("#academy-transfer-panel")).to_be_hidden()

                # Reset clears progress/language and relocks later lessons.
                page.locator("#academy-reset").click()
                expect(page.locator("#academy-progress")).to_contain_text("0 / 7")
                expect(page.locator("html")).to_have_attribute("lang", "vi")
                page.wait_for_function("window.location.hash === '#lesson/vectors'")
                expect(page.locator("[data-lesson-title]")).to_have_text("Trạng thái vectơ")
                assert page.evaluate("localStorage.getItem('neuralese.academy.progress.v1')") is None
                expect(page.locator("#academy-nav a").nth(1)).to_have_attribute(
                    "aria-disabled", "true"
                )
                page.evaluate("window.location.hash = '#lesson/evidence'")
                assert_hash(page, "#lesson/vectors")
                expect(page.locator("[data-lesson-title]")).to_have_text("Trạng thái vectơ")
                expect(page.locator("#academy-nav a").nth(6)).to_have_attribute(
                    "aria-disabled", "true"
                )

                # Import rejects malformed JSON, then restores exported progress via file picker.
                before_import = page.evaluate(
                    "localStorage.getItem('neuralese.academy.progress.v1')"
                )
                page.locator("#academy-import").click()
                expect(page.locator("#academy-transfer-panel")).to_be_visible()
                expect(page.locator("#academy-import-file-row")).to_be_visible()
                page.fill("#academy-transfer-json", "{")
                page.locator("#academy-apply-import").click()
                expect(page.locator("#academy-transfer-status")).to_contain_text("JSON")
                assert (
                    page.evaluate("localStorage.getItem('neuralese.academy.progress.v1')")
                    == before_import
                )
                page.set_input_files(
                    "#academy-import-file",
                    files=[{
                        "name": "progress.json",
                        "mimeType": "application/json",
                        "buffer": exported_json.encode("utf-8"),
                    }],
                )
                page.wait_for_function(
                    "() => document.getElementById('academy-transfer-json').value.includes('neuralese-academy-progress')"
                )
                page.locator("#academy-apply-import").click()
                expect(page.locator("#academy-progress")).to_contain_text("7 / 7 lessons")
                expect(page.locator("html")).to_have_attribute("lang", "en")
                expect(page.locator("[data-lesson-title]")).to_have_text(
                    "Multiple slots and matched budgets"
                )
                assert page.evaluate("localStorage.getItem('neuralese.academy.progress.v1')") is not None
                page.locator("#academy-reset").click()
                expect(page.locator("#academy-progress")).to_contain_text("0 / 7")
                expect(page.locator("html")).to_have_attribute("lang", "vi")

                # Optional appendix and reference pages work offline.
                page.goto(base + "/academy/appendix.html", wait_until="load")
                expect(page).to_have_title(re.compile(r"Advanced appendix"))
                expect(page.locator("#appendix-title")).to_have_text(
                    "Phụ lục nâng cao: vị trí tầng"
                )
                expect(page.locator("#appendix-remaining")).to_have_text("13")
                page.select_option("#appendix-target", "24")
                expect(page.locator("#appendix-remaining")).to_have_text("5")
                page.goto(base + "/academy/reference.html", wait_until="load")
                expect(page).to_have_title(re.compile(r"Thuật ngữ"))
                page.wait_for_function(
                    "() => document.querySelectorAll('#reference-claims .claim-card').length === 56"
                )
                expect(page.locator("#claims-count")).to_contain_text("56 / 56")
                page.fill("#reference-search", "C56")
                page.wait_for_function(
                    """() => {
                      const cards = document.querySelectorAll('#reference-claims .claim-card');
                      return cards.length > 0 && cards.length < 56 &&
                        Boolean(document.querySelector('#reference-claims .claim-card[data-claim-id="C56"]'));
                    }"""
                )
                expect(page.locator('#reference-claims .claim-card[data-claim-id="C56"]')).to_have_count(1)
                page.fill("#reference-search", "")
                page.select_option("#reference-status", "demo")
                page.wait_for_function(
                    "() => document.querySelectorAll('#reference-claims .claim-card').length > 0 && document.querySelectorAll('#reference-claims .claim-card').length < 56"
                )
                demo_only = page.evaluate(
                    "() => [...document.querySelectorAll('#reference-claims .claim-card .academy-status')].every(node => node.textContent.includes('demo'))"
                )
                assert demo_only, "status filter must only show demo claims"
                page.select_option("#reference-status", "")
                page.fill("#reference-search", "NTP")
                page.wait_for_function(
                    "() => document.querySelectorAll('#reference-glossary .academy-card').length > 0"
                )

                # Embedded lab is available offline and loads its same-origin root iframe.
                page.goto(base + "/academy/lab.html", wait_until="load")
                expect(page).to_have_title(re.compile(r"Explore the lab"))
                expect(page.locator("#lab-frame")).to_have_attribute("src", "../index.html")
                page.locator("#lab-frame").scroll_into_view_if_needed()
                page.wait_for_function(
                    """() => {
                      const frame = document.getElementById('lab-frame');
                      return Boolean(
                        frame &&
                        frame.contentDocument &&
                        frame.contentDocument.readyState === 'complete' &&
                        frame.contentDocument.title
                      );
                    }"""
                )

                if page_errors:
                    raise AssertionError(f"Academy page errors: {page_errors}")

                print(
                    "academy browser smoke: offline PWA, 7 lessons, appendix, reference, language, "
                    "keyboard, reload, reset, lock fallback, embedded lab OK"
                )
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
