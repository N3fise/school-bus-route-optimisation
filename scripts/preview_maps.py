from pathlib import Path
from functools import partial
from http.server import (
    SimpleHTTPRequestHandler,
    ThreadingHTTPServer
)
from urllib.parse import quote
import argparse


BASE_DIR = Path(__file__).resolve().parents[1]

MAP_DIRECTORY = BASE_DIR / "data" / "results"


def main():

    parser = argparse.ArgumentParser(
        description="Local HTML map preview server"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8080
    )

    args = parser.parse_args()

    if not MAP_DIRECTORY.exists():

        print("Map directory not found.")

        return

    maps = sorted(
        MAP_DIRECTORY.glob("*.html")
    )

    if not maps:

        print("No HTML maps found.")

        return

    handler = partial(
        SimpleHTTPRequestHandler,
        directory=str(MAP_DIRECTORY)
    )

    try:

        server = ThreadingHTTPServer(
            ("127.0.0.1", args.port),
            handler
        )

    except OSError as error:

        print(f"Server could not start: {error}")

        print("Try another port using --port 8081")

        return

    base_url = (
        f"http://127.0.0.1:{args.port}"
    )

    print("=" * 65)
    print("KARWA | MAP PREVIEW SERVER")
    print("=" * 65)

    print(f"\nAvailable maps: {len(maps)}")

    for index, map_file in enumerate(
        maps,
        start=1
    ):

        print(f"\n{index}. {map_file.name}")

        print(
            f"   {base_url}/{quote(map_file.name)}"
        )

    print("\n===== ALL MAPS =====")

    print(base_url)

    print("\nOpen any URL in your browser.")

    print("Press Ctrl+C to stop the server.")

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print("\nMap preview server stopped.")

    finally:

        server.server_close()


if __name__ == "__main__":
    main()