import argparse
import shlex
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(prog="cipherlab", description="Analyse and crack classical ciphers.")
    p.add_argument("--web", action="store_true", help="serve the app to a browser instead of this terminal")
    p.add_argument("--port", type=int, default=8017, help="port for --web (default 8017)")
    p.add_argument("--sample", default="caesar", help="sample to open first")
    p.add_argument("--k4", action="store_true", help="print the Kryptos K4 clues and what they prove, then exit")
    a = p.parse_args()
    if a.k4:
        from .kryptos import sheet

        print(sheet())
    elif a.web:
        from textual_serve.server import Server

        root = str(Path(__file__).parent.parent)
        cmd = ["env", f"PYTHONPATH={root}", sys.executable, "-m", "cipherlab", "--sample", a.sample]
        Server(shlex.join(cmd), host="localhost", port=a.port, title="Cipherlab").serve()
    else:
        from .app import CipherLab

        CipherLab(a.sample).run()


if __name__ == "__main__":
    main()
