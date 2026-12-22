"""Entry point: python -m wp config.json"""
import argparse
import logging

from .config import Config
from .server import run


def main():
    ap = argparse.ArgumentParser(prog="waypoint")
    ap.add_argument("config", nargs="?", default="config.json")
    ap.add_argument("--db", default="waypoint.db")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(args.config, args.db, args.host, args.port)


if __name__ == "__main__":
    main()