"""Compile the seeker AI, generated navigation libraries and zone script."""

import argparse
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Build against the synthetic test fixture using a local Zandronum ACC."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acc", default="acc", help="Zandronum ACC executable")
    parser.add_argument("--include", type=Path, help="directory containing zcommon.acs")
    options = parser.parse_args()
    path = shutil.which(options.acc)
    if not path:
        parser.error("Install Zandronum ACC or provide its path with --acc")
    compiler = Path(path).resolve()
    include = options.include or compiler.parent.parent / "share/acc"
    if not (include / "zcommon.acs").is_file():
        parser.error("Specify the directory containing zcommon.acs with --include")
    fixture = runpy.run_path(str(ROOT / "tests/test_navigation.py"))
    with tempfile.TemporaryDirectory() as directory:
        build = Path(directory)
        fixture["generate"](build)
        zone = build / "zone.acs"
        zone.write_text('#include "zcommon.acs"\n#include "zones.acs"\n')
        sources = (
            zone,
            build / "nav/NVTEST.acs",
            build / "nav/NVINDEX.acs",
            ROOT / "bots/SEEKER.acs",
        )
        for source in sources:
            output = build / (source.stem + ".o")
            result = subprocess.run(
                [
                    compiler,
                    "-i",
                    include.resolve(),
                    "-i",
                    ROOT / "maps/lib",
                    "-i",
                    ROOT / "bots",
                    "-i",
                    build,
                    source,
                    output,
                ],
                cwd=build,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode or not output.exists() or not output.stat().st_size:
                raise SystemExit(
                    f"Failed to compile {source.name}\n{result.stdout}\n{result.stderr}"
                )
            print(f"{source.name} compiled ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
