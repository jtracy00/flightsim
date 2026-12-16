#!/bin/sh
# Create the build-tool Python environment in tools/.venv (WORKPLAN 1.1). Safe to re-run.
#   sh tools/setup.sh            # create or update
#   sh tools/setup.sh --check    # only check that everything imports
# Uses uv when installed (fast, can fetch a Python), else python3 -m venv + pip. Needs the internet only
# for the first install (build time); the sim itself never does.
set -e
cd "$(dirname "$0")/.."
VENV=tools/.venv
PY=$VENV/bin/python
WANT=3.15

if [ "$1" != "--check" ]; then
  if command -v uv >/dev/null 2>&1; then
    [ -x "$PY" ] || uv venv --python "$WANT" "$VENV"
    VIRTUAL_ENV="$PWD/$VENV" uv pip install -q -r tools/requirements.txt
  else
    BASE=$(command -v "python$WANT" || command -v python3)
    [ -x "$PY" ] || "$BASE" -m venv "$VENV"
    "$PY" -m pip install -q --upgrade pip
    "$PY" -m pip install -q -r tools/requirements.txt
  fi
fi

"$PY" -I -c "import numpy, scipy, PIL, rasterio, pyproj, shapely, requests, trimesh; print('python', __import__('sys').version.split()[0], 'ok: numpy', numpy.__version__, 'rasterio', rasterio.__version__, 'gdal', rasterio.__gdal_version__)"
status=0
if command -v pdal >/dev/null 2>&1; then echo "pdal $(pdal --version 2>/dev/null | grep -o 'pdal [0-9.]*' | head -1 | cut -d' ' -f2) ok"
else echo "MISSING pdal CLI (lidar tiles): brew install pdal"; status=1; fi
if command -v blender >/dev/null 2>&1; then echo "blender ok"
else echo "missing blender (only for tree/jet asset work): brew install --cask blender"; fi
exit $status
