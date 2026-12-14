"""Package both user interfaces as self-contained HTML."""

from .encode import ROOT
import json


def main():
    web = ROOT / "web"
    demo = (ROOT / "artifacts/demo.json").read_text()
    assert json.loads(demo)["metrics"] == json.loads(
        (ROOT / "artifacts/metrics.json").read_text()
    ), "Regenerate demos"
    js = (web / "bundle.js").read_text(encoding="utf8")
    notice = (web / "THIRD_PARTY.txt").read_text(encoding="utf8")
    css = (web / "style.css").read_text(encoding="utf8")
    for live, target in [(False, ROOT / "docs/index.html"), (True, web / "live.html")]:
        target.write_text(
            f"""<!doctype html><html lang="en"><head><!-- {notice} -->
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prism · Multimodal sentiment studio</title><style>{css}</style></head>
<body><div id="root"></div><script>window.LIVE={json.dumps(live)};window.DATA={demo};</script>
<script>{js}</script></body></html>""",
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
