"""The live plant dashboard.

    python -m wsc.dashboard                 start the local server and open the page in the browser
    python -m wsc.dashboard --no-browser    start the server only (the GUI shows the page in its own window)
    python -m wsc.dashboard --port 9000     another port (default 8765; the next free one is taken if it is busy)
    python -m wsc.dashboard --cpu           run the models on the CPU

The page is served on 127.0.0.1 only. Started by dashboard.bat, by "run.bat dashboard" and by gui.bat.
Stop it with Ctrl+C, with "Quit" on the page, or by closing the page: with --exit-when-idle the server
ends by itself once no page has asked for anything for that many seconds and no run is in progress.
"""
from __future__ import annotations

import argparse
import sys
import webbrowser

from .server import App, DashboardServer


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m wsc.dashboard", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (0: any free port)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page in the default browser")
    ap.add_argument("--cpu", action="store_true", help="run the models on the CPU even if a GPU is present")
    ap.add_argument("--exit-when-idle", type=float, default=0.0, metavar="SECONDS",
                    help="stop when no page has asked for anything for this long (0: never)")
    args = ap.parse_args(argv)
    try:
        server = DashboardServer(args.port, App(cpu=args.cpu))
    except OSError as e:
        print(f"[dashboard] ERROR: {e}", flush=True)
        return 1
    # the GUI reads this line to learn the address
    print(f"[dashboard] listening on {server.url}", flush=True)
    print("[dashboard] stop with Ctrl+C, or with Quit on the page", flush=True)
    if args.exit_when_idle > 0:
        server.watch_idle(args.exit_when_idle)
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("[dashboard] stopping", flush=True)
        if server.app.session is not None:
            server.app.session.stop()
            server.app.session.join(10)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
