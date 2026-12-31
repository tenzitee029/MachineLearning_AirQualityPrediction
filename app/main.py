import webview

from app.model_loader import ROOT
from app.bridge import AppAPI


APP_DIR = ROOT / "app"


def load_interface():
    html = (APP_DIR / "templates/index.html").read_text(
        encoding="utf-8-sig"
    )

    css = (APP_DIR / "static/css/style.css").read_text(
        encoding="utf-8-sig"
    )

    js = (APP_DIR / "static/js/main.js").read_text(
        encoding="utf-8-sig"
    )

    html = html.replace(
        "<!-- APP_CSS -->",
        f"<style>{css}</style>"
    )

    html = html.replace(
        "<!-- APP_JS -->",
        f"<script>{js}</script>"
    )

    return html


def main():
    api = AppAPI()

    webview.create_window(
        title="Dự đoán chất lượng không khí TP.HCM",
        html=load_interface(),
        js_api=api,
        width=1366,
        height=900,
        min_size=(900, 650)
    )

    webview.start()


if __name__ == "__main__":
    main()