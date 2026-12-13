"""Bundle six small models and the two local scripts into one HTML file."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent / "field.html"
MODELS = {22: 4, 30: 5, 40: 5}


def models():
    full = {
        str(n): (ROOT.parent / "binary" / f"agent-{n}-{bits}bit.bin").read_bytes().hex()
        for n, bits in MODELS.items()
    }
    slim = {
        f"s{n}": (ROOT.parent / "binary" / f"compact-{n}.bin").read_bytes().hex()
        for n in (14, 17, 22)
    }
    return {**full, **slim}


def render():
    template = (ROOT / "template.html").read_text()
    for marker, source in [
        ("__MODELS__", json.dumps(models())),
        ("/*ENGINE*/", (ROOT / "engine.js").read_text()),
        ("/*INTERFACE*/", (ROOT / "interface.js").read_text()),
    ]:
        template = template.replace(marker, source)
    return template


if __name__ == "__main__":
    OUTPUT.write_text(render())
    print(OUTPUT.name, OUTPUT.stat().st_size, "bytes")
