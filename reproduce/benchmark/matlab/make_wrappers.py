"""Generate the Benamou et al. benchmark wrapper from the separately obtained, pinned ConstrainedOT.m."""

import argparse
import hashlib
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent

# Each edit replaces a zero-based half-open range of LF-normalized source lines.
# The fingerprints tie these offsets to the exact upstream files.
EDITS = {
    "ConstrainedOT.m": (
        (0, 1, b"function [gamma,q1,q2,q3,count] = ConstrainedOT_lcot(x,y,m,n,gamma0,hbar,lambda,tol)\n"),
        (39, 40, b"while (err)>tol \n"),
        (78, 85, b""),
        (87, 88, b""),
    ),
}


def verify(payload, expected, name):
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {name} (expected {expected}, got {actual})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bregmanot", type=Path, help="path to the original ConstrainedOT.m")
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("BIPPA_MATLAB_WRAPPERS") or HERE / "wrappers"))
    args = parser.parse_args()
    if args.bregmanot is None:
        parser.error("provide --bregmanot")

    pins = json.loads((HERE / "PINS.json").read_text())
    sources = {}
    try:
        if args.bregmanot is not None:
            payload = args.bregmanot.read_bytes()
            verify(payload, pins["ConstrainedOT.m"], args.bregmanot)
            sources["ConstrainedOT.m"] = payload

        wrappers = {}
        for name, payload in sources.items():
            lines = payload.replace(b"\r\n", b"\n").splitlines(keepends=True)
            for start, stop, replacement in reversed(EDITS[name]):
                lines[start:stop] = [replacement]
            target = f"{Path(name).stem}_lcot.m"
            wrapper = b"".join(lines)
            verify(wrapper, pins[f"wrappers/{target}"], target)
            wrappers[target] = wrapper

        args.output.mkdir(parents=True, exist_ok=True)
        for name, payload in wrappers.items():
            path = args.output / name
            path.write_bytes(payload)
            print(path)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
