from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SETUP_INSTRUCTIONS = """Get set up in 3 steps:

  1. Get a free Gemini API key: https://aistudio.google.com/app/apikey
  2. Run:  python main.py --setup
  3. Drop .md/.txt files into documents/ and run:  python main.py
"""


def run_setup() -> int:
    from rag.config import load_config, setup_logging

    setup_logging(ROOT)
    load_config(ROOT)
    key = input("Paste your Gemini API key: ").strip()
    if len(key) < 10:
        print("That key looks too short - please paste the full key from AI Studio.")
        return 1
    env_path = ROOT / ".env"
    existing = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    lines = [
        line for line in existing.splitlines() if not line.startswith("GEMINI_API_KEY=")
    ]
    lines.append(f"GEMINI_API_KEY={key}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Key saved to .env")
    print("Downloading the embedding model (first time only, ~90 MB)...")
    from rag.embedder import MiniLMEmbedder

    MiniLMEmbedder().embed(["warm up"])
    print("Done. Next: add files to documents/ and run:  python main.py")
    return 0


def run_default() -> int:
    from rag.config import PreflightState, load_config, preflight, setup_logging

    setup_logging(ROOT)
    cfg = load_config(ROOT)
    state, message = preflight(cfg)
    if state == PreflightState.NO_DOCUMENTS:
        print(message)
        return 0
    if state == PreflightState.MISSING_KEY:
        print(message)
        print()
        print(SETUP_INSTRUCTIONS)
        return 0
    from rag.ingest import format_report, ingest_all

    report = ingest_all(cfg)
    print(format_report(report))
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "ui" / "app.py"),
            "--global.headless",
            "true",
        ]
    )


def run_api() -> int:
    from rag.config import load_config, setup_logging

    setup_logging(ROOT)
    cfg = load_config(ROOT)
    import uvicorn

    from api.main import app

    uvicorn.run(app, host=cfg.api_host, port=cfg.api_port)
    return 0


def run_ingest() -> int:
    from rag.config import load_config, setup_logging
    from rag.ingest import format_report, ingest_all

    setup_logging(ROOT)
    cfg = load_config(ROOT)
    report = ingest_all(cfg)
    print(format_report(report))
    return 0


def run_eval() -> int:
    from evals.run_evals import run

    return run()


def run_calibrate() -> int:
    from rag.calibrate import calibrate

    return calibrate(ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="rag-chatbot",
        description="Chat with your own documents - drop files in documents/ and run.",
    )
    parser.add_argument(
        "--setup", action="store_true", help="guided first-time setup (API key + model download)"
    )
    parser.add_argument("--ingest", action="store_true", help="(re)index documents/ then exit")
    parser.add_argument("--api", action="store_true", help="serve the REST API instead of the UI")
    parser.add_argument(
        "--eval", action="store_true", help="run the evals harness on the golden set"
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="measure on-topic vs off-topic similarity to pick the refusal threshold",
    )
    args = parser.parse_args()

    if args.setup:
        return run_setup()
    if args.ingest:
        return run_ingest()
    if args.api:
        return run_api()
    if args.eval:
        return run_eval()
    if args.calibrate:
        return run_calibrate()
    return run_default()


if __name__ == "__main__":
    sys.exit(main())
