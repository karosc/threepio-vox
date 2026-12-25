"""Command-line interface, including the Home Assistant app entry point."""

import argparse
import asyncio
import json
import logging
import os
import socket
import sys
import urllib.request
from functools import partial
from pathlib import Path

from . import assets
from .engine import Voice
from .server import serve
from .speech import wav

NAME = "threepio-3.0"
LOG = logging.getLogger("threepio")


def threads(value):
    n = int(value)
    if not 1 <= n <= 32:
        raise argparse.ArgumentTypeError("Choose 1–32 threads")
    return n


def parse(argv):
    p = argparse.ArgumentParser(prog="threepio")
    p.add_argument(
        "--home",
        type=Path,
        default=Path(os.environ.get("VOX_HOME", "private")),
        help="Model directory (default VOX_HOME or ./private)",
    )
    cmds = p.add_subparsers(dest="command", required=True)
    setup = cmds.add_parser("setup", help="Download and verify pinned assets")
    setup.add_argument(
        "--training", action="store_true", help="Include full training weights"
    )
    setup.add_argument(
        "--published",
        action="store_true",
        help="Also download the published voice sample",
    )
    setup.add_argument(
        "--source", type=Path, help="Copy from an existing verified asset folder"
    )
    setup.add_argument(
        "--offline", action="store_true", help="Verify without downloading"
    )
    cmds.add_parser("ha", help="Start inside Home Assistant Supervisor")
    train = cmds.add_parser(
        "train", help="Fit a speaker projection using train/ and valid/ WAVs"
    )
    train.add_argument("dataset", type=Path)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--output", "-o", type=Path, required=True)
    gen = cmds.add_parser("say", help="Write a 24 kHz mono WAV")
    gen.add_argument("text", nargs="?", help="Or pipe UTF-8 text via stdin")
    gen.add_argument("--output", "-o", type=Path, required=True)
    server = cmds.add_parser("serve", help="Start a persistent Wyoming server")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=10200)
    server.add_argument("--name", default=NAME)
    for cmd in (train, gen, server):
        cmd.add_argument(
            "--reference",
            type=Path,
            help="1–20 second WAV (default HOME/reference.wav)",
        )
        cmd.add_argument("--torch-threads", type=threads, default=4)
    for cmd in (gen, server):
        cmd.add_argument("--effect", choices=["double", "dry"], default="double")
        cmd.add_argument(
            "--speed",
            type=float,
            default=1.0,
            help="Speaking speed (0.80 to 1.20, default 1.00)",
        )
        cmd.add_argument(
            "--gain-db",
            type=float,
            default=0,
            help="Output gain in dB (-18 to +12, default 0)",
        )
        cmd.add_argument("--gguf-threads", type=threads, default=5)
        cmd.add_argument("--adapter", type=Path, help="Optional projection from train")
    for cmd in (train, gen):
        cmd.add_argument("--seed", type=int, default=42 if cmd == train else None)
    return p.parse_args(argv)


def announce(port):
    token = os.environ.get("SUPERVISOR_TOKEN")
    if not token:
        return
    host = socket.gethostname()
    payload = {"service": "wyoming", "config": {"host": host, "port": port}}
    req = urllib.request.Request(
        "http://supervisor/discovery",
        json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            if json.load(response).get("result") != "ok":
                raise ValueError("Discovery rejected")
        LOG.info("Wyoming discovery sent")
    except (OSError, ValueError):
        LOG.warning("Automatic discovery failed. Connect manually to %s:%s", host, port)


def ha_voice(home, options, config_dir):
    """Read only the app-specific configuration mount and private model directory."""
    published = options.get("published_reference", False)
    reference = home / assets.REF if published else config_dir / "reference.wav"
    if not published and not reference.is_file():
        raise ValueError(
            "Put reference.wav in the app configuration directory or enable published_reference"
        )
    adapter = config_dir / "adapter.safetensors" if options.get("use_adapter") else None
    if adapter and not adapter.is_file():
        raise ValueError(
            "Add adapter.safetensors to the app configuration directory or disable use_adapter"
        )
    assets.fetch(
        home, published=published, offline=not options.get("download_models", True)
    )
    return partial(
        Voice,
        home,
        reference,
        verified=True,
        adapter=adapter,
        effect=options.get("effect", "double"),
        gain_db=options.get("gain_db", 0),
        speed=options.get("speed", 1.0),
        gguf_threads=threads(options.get("gguf_threads", 5)),
        torch_threads=threads(options.get("torch_threads", 4)),
    )


def run(args):
    home = args.home.resolve()
    if args.command == "setup":
        assets.fetch(
            home,
            training=args.training,
            published=args.published,
            source=args.source,
            offline=args.offline,
        )
        print("Verified", home)
        return
    if args.command == "ha":
        opts = json.loads(Path("/data/options.json").read_text(encoding="utf-8-sig"))
        factory = ha_voice(home, opts, Path("/config"))
        asyncio.run(
            serve(factory, "0.0.0.0", 10200, opts.get("voice_name", NAME), announce)
        )
        return
    ref = args.reference or home / assets.REF
    if args.command == "train":
        from .training import train

        train(
            home,
            ref,
            args.dataset,
            args.output,
            epochs=args.epochs,
            lr=args.lr,
            threads=args.torch_threads,
            seed=args.seed,
        )
        return
    factory = partial(
        Voice,
        home,
        ref,
        effect=args.effect,
        gain_db=args.gain_db,
        speed=args.speed,
        adapter=args.adapter,
        gguf_threads=args.gguf_threads,
        torch_threads=args.torch_threads,
    )
    if args.command == "serve":
        asyncio.run(serve(factory, args.host, args.port, args.name))
        return
    text = args.text
    if text is None:
        if sys.stdin.isatty():
            raise ValueError("Provide text or pipe it to stdin")
        text = sys.stdin.buffer.read(12001).decode("utf8")
    if args.output.exists():
        raise FileExistsError("Choose a new output path")
    voice = factory()
    if args.seed is not None:
        import numpy as np
        import torch

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    seconds = wav(voice, text, args.output)
    print(f"Wrote {seconds:.2f}s to {args.output}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Libraries may include user text in diagnostics.
    for name in ("voxtream", "transformers", "httpx"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    args = parse(sys.argv[1:])
    try:
        run(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0
