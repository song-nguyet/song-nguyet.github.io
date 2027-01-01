#!/usr/bin/env python3
"""Real Chromium smoke test for the bilingual Academy and offline PWA cache."""
from __future__ import annotations

import functools
import http.server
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
                    "() => document.querySelectorAll('#reference-claims .academy-card').length > 0"
                )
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
