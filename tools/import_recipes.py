"""Administrative import via public API; standard library only."""
import argparse
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8088")
    parser.add_argument("--source", choices=["seed", "input_docs", "configured_web"], default="seed")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = {}
    if (root / ".env").exists():
        for line in (root / ".env").read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip().strip('"').strip("'")
    env.update(os.environ)
    token = ""

    def api(method, path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(args.base_url.rstrip("/") + "/api" + path, data=body, method=method,
                          headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})})
        with urlopen(request, timeout=15) as response:
            return json.load(response)

    login = api("POST", "/auth/login", {"email": env["BOOTSTRAP_ADMIN_EMAIL"], "password": env["BOOTSTRAP_ADMIN_PASSWORD"]})
    token = login["access_token"]
    job = api("POST", "/imports", {"source": args.source})
    print("Import started | source: " + args.source)
    for _ in range(1200):
        state = api("GET", "/imports/" + job["id"])
        if state["status"] in {"completed", "failed"}:
            print("Import | " + state["status"] + " | " + json.dumps(state["result"], ensure_ascii=True))
            output = root / "data/verification" / ("import_" + args.source + ".json")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"source": args.source, "status": state["status"], **state["result"]}, indent=2), encoding="utf-8")
            return int(state["status"] != "completed")
        time.sleep(1)
    print("Import timeout; inspect recipes logs and job " + job["id"])
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (HTTPError, URLError, KeyError) as error:
        print("ERROR | " + type(error).__name__ + (" " + str(error.code) if isinstance(error, HTTPError) else "") + " | check services and .env")
        raise SystemExit(1)
