"""Check the exchange API keys work and are READ-ONLY. Run on your own computer.

Reads keys from ~/regime-lab-secrets/.env (or the file given by REGIME_LAB_ENV).
Never prints keys, secrets or balances. Places no orders: the Kraken trade check uses
validate=true, which Kraken checks but never submits.

    python scripts/check_keys.py
"""
import base64
import hashlib
import hmac
import os
import sys
import time
import urllib.parse
from pathlib import Path

import requests

ENV = Path(os.environ.get("REGIME_LAB_ENV", Path.home() / "regime-lab-secrets" / ".env"))


def load_env(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"No key file at {path}")
    if path.stat().st_mode & 0o077:
        print(f"WARNING: {path} is readable by other users. Run: chmod 600 {path}")
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def check_binance(key: str, secret: str) -> bool:
    q = urllib.parse.urlencode({"timestamp": int(time.time() * 1000), "recvWindow": 10000})
    sig = hmac.new(secret.encode(), q.encode(), hashlib.sha256).hexdigest()
    r = requests.get(f"https://api.binance.com/sapi/v1/account/apiRestrictions?{q}&signature={sig}",
                     headers={"X-MBX-APIKEY": key}, timeout=20)
    if r.status_code != 200:
        print(f"Binance: key REJECTED ({r.status_code}): {r.json().get('msg', r.text)[:200]}")
        return False
    p = r.json()
    risky = {k: v for k, v in p.items() if k.startswith("enable") and k != "enableReading" and v}
    print(f"Binance: key works. reading={p.get('enableReading')} ip_restricted={p.get('ipRestrict')}")
    if risky:
        print(f"Binance: NOT read-only, these are switched on: {', '.join(risky)}. Untick them in API Management.")
        return False
    if not p.get("ipRestrict"):
        print("Binance: tip: restrict the key to your home IP for extra safety.")
    print("Binance: read-only confirmed.")
    return True


def _kraken(path: str, data: dict, key: str, secret: str) -> dict:
    data = {"nonce": str(int(time.time() * 1000)), **data}
    post = urllib.parse.urlencode(data)
    msg = path.encode() + hashlib.sha256((data["nonce"] + post).encode()).digest()
    sig = base64.b64encode(hmac.new(base64.b64decode(secret), msg, hashlib.sha512).digest()).decode()
    r = requests.post("https://api.kraken.com" + path, data=data,
                      headers={"API-Key": key, "API-Sign": sig}, timeout=20)
    return r.json()


def check_kraken(key: str, secret: str) -> bool:
    b = _kraken("/0/private/Balance", {}, key, secret)
    if b.get("error"):
        print(f"Kraken: key REJECTED: {b['error']}")
        return False
    print(f"Kraken: key works (can read balances).")
    time.sleep(1)
    # validate=true: Kraken checks the order but never places it.
    t = _kraken("/0/private/AddOrder", {"pair": "XBTUSD", "type": "buy", "ordertype": "limit",
                                       "price": "1", "volume": "0.0001", "validate": "true"}, key, secret)
    if any("Permission denied" in e for e in t.get("error", [])):
        print("Kraken: read-only confirmed (trading is refused).")
        return True
    print(f"Kraken: NOT read-only, the key may be able to trade ({t.get('error') or 'order validated'}). "
          "Untick the Trade permissions.")
    return False


if __name__ == "__main__":
    env = load_env(ENV)
    ok = True
    if env.get("BINANCE_API_KEY"):
        ok &= check_binance(env["BINANCE_API_KEY"], env["BINANCE_API_SECRET"])
    else:
        print("Binance: no key in file.")
    if env.get("KRAKEN_API_KEY"):
        ok &= check_kraken(env["KRAKEN_API_KEY"], env["KRAKEN_API_SECRET"])
    else:
        print("Kraken: no key in file.")
    sys.exit(0 if ok else 1)
