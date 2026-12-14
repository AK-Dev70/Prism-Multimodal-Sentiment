"""Check offline and live interfaces. Start the local API before this test."""

from pathlib import Path
import os, sys, json
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("PRISM_BROWSER"))
    for live in (False, True):
        p = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.set_default_timeout(15000)
        p.goto("http://127.0.0.1:8751" if live else (root / "docs/index.html").as_uri())

        def click(label):
            print(label, flush=True)
            p.get_by_role("button", name=label, exact=True).click()

        def snap(label):
            if "--capture" in sys.argv and not live:
                p.screenshot(path=str(root / "docs" / (label + ".png")))

        p.wait_for_selector(".map")
        assert "[object Object]" not in p.locator("textarea").input_value()
        snap("studio")
        p.get_by_label("Example", exact=True).select_option("3")
        p.wait_for_selector(".Opposite")
        click("Text")
        p.wait_for_selector(".hero h2:text('Negative')")
        assert not p.locator(".map").count()
        click("Image")
        assert p.locator(".map span").count() == 16
        click("Both")
        if live:
            p.get_by_label("Caption", exact=True).fill("So happy to be home again!")
            p.locator("input[type=file]").set_input_files(root / "examples/chelsea.png")
            click("Analyze input →")
            p.wait_for_selector(".map")
        assert "[object Object]" not in p.locator("textarea").input_value()
        with p.expect_download() as dl:
            p.locator(".export").click()
        check = json.loads(dl.value.path().read_text())
        assert len(check["analysis"]["patches"]) == 16
        if live:
            assert check["caption"].startswith("So happy")
        click("Evaluation")
        snap("evaluation")
        click("Accuracy")
        p.locator(".bench").last.click()
        assert "Class prior" in p.locator(".twins h3").last.inner_text()
        for w in (390, 320, 768, 1024):
            p.set_viewport_size({"width": w, "height": 844})
            for view in ("Evaluation", "Studio"):
                click(view)
                assert p.evaluate("document.body.scrollWidth<=innerWidth"), (w, view)
                if w == 390 and view == "Studio":
                    snap("mobile")
        assert not errors, errors
        print("Passed", "live" if live else "offline")
        p.close()
    browser.close()
