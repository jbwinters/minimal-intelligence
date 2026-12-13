"""Ship a standalone laboratory with the actual scalar language models."""

import json

from meaning.lm import ROOT

OUTPUT = ROOT.parent / "meaning.html"


def models():
    data = json.loads((ROOT / "scale.json").read_text())
    return {
        r["arm"] + str(r["seed"]): {k: r[k] for k in ("gain", "embedding", "bias")}
        for r in data["rows"]
    }


def render():
    out = (ROOT / "lab.html").read_text()
    for marker, src in [
        ("__MODELS__", json.dumps(models(), separators=(",", ":"))),
        ("/*LAB*/", (ROOT / "lab.js").read_text()),
        ("/*VIEW*/", (ROOT / "view.js").read_text()),
    ]:
        out = out.replace(marker, src)
    return out


if __name__ == "__main__":
    OUTPUT.write_text(render())
    print(OUTPUT.name, OUTPUT.stat().st_size, "bytes")
