"""Start the web app:  python -m web  [--port 8000] [--no-key]

Prints the address and a QR code. Open it on a phone connected to the same network as the laptop
(on the real car: the phone joins the car's WiFi too, like the laptop).
"""

import argparse
import json
import socket
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / "config" / "web.json"


def lan_address() -> str:
    """The laptop's address on the local network (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def print_qr(url: str):
    """Show the link as a QR code in the terminal."""
    try:
        import qrcode
    except ImportError:
        print("(pip install qrcode to show a QR code here)")
        return
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.print_ascii(invert=True)


def main():
    """Start the server and print the link for the phone."""
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Amazing Race web app")
    parser.add_argument("--port", type=int, default=settings.get("port", 8000))
    parser.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = reachable from the phone")
    parser.add_argument("--no-key", action="store_true", help="do not ask for the session key (only on a private network)")
    args = parser.parse_args()

    import uvicorn
    from web.cloud import CloudSync
    from web.server import create_app

    cloud_cfg = settings.get("cloud", {})
    cloud = CloudSync(collection=cloud_cfg.get("collection", "races"))
    app = create_app(key="" if args.no_key else None, cloud=cloud, auto_sync=cloud_cfg.get("auto_sync", True))
    url = f"http://{lan_address()}:{args.port}/" + (f"?key={app.state.key}" if app.state.key else "")
    print("\n  Amazing Race - web app")
    print(f"  Open on the phone (same WiFi as this laptop):\n    {url}\n")
    print_qr(url)
    print(f"  Cloud copy: {'ON (Firebase)' if cloud.enabled else 'off - ' + str(cloud.error)}")
    print("  Stop the server: Ctrl+C (a running race is stopped first)\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
