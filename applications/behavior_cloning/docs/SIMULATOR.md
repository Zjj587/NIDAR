# Legacy Lift Simulator

This adapter targets Linux x86-64, Python 3.10, MuJoCo **2.00**, and the
original robomimic Lift PH data. Policy computation can run on CPU; headless
rendering still needs a working graphics backend. The route below uses an
NVIDIA driver with EGL, a C/C++ compiler, Python development headers and CMake.
Check that `nvidia-smi`, `gcc --version` and `cmake --version` work first.
This guide does not install or replace system drivers.

Do not replace the simulator with current `mujoco` or current robosuite and
reuse the old policies or scores. Use the [official legacy data](DATA.md).

## 1. Python Dependencies

Activate a dedicated Python 3.10 environment. All commands below run from
`applications/behavior_cloning` in the NIDAR checkout.

```bash
python -m pip install -r requirements.txt
python -m pip install setuptools==65.5.1 wheel
python -m pip install --no-build-isolation -r requirements-simulator.txt
```

Install the CPU/CUDA PyTorch build appropriate to your machine before these
commands when necessary. The dependencies do not include simulator assets.

## 2. Pinned Sources And Assets

Use a new runtime directory. Keep all upstream license/notice files.

```bash
mkdir -p runtime/vendor runtime/downloads
git clone --depth 1 --branch v0.1 https://github.com/ARISE-Initiative/robomimic.git runtime/vendor/robomimic
git clone --depth 1 --branch offline_study https://github.com/ARISE-Initiative/robosuite.git runtime/vendor/robosuite
git -C runtime/vendor/robomimic rev-parse HEAD
git -C runtime/vendor/robosuite rev-parse HEAD
```

The hashes must be, respectively:

```text
2804dd97dd1625ec861298a35cb677129d3bfacc
d9baa17d5328d7b0ec15ecda54c76c61bb983124
```

Stop if they differ. Version labels `0.1.0` and `1.2.0` alone are insufficient.
For the binding, download the source distribution, not a newer mujoco-py:

```bash
python -m pip download --no-deps --no-binary=:all: --no-build-isolation mujoco-py==2.0.2.13 -d runtime/downloads
sha256sum runtime/downloads/mujoco-py-2.0.2.13.tar.gz
tar -xzf runtime/downloads/mujoco-py-2.0.2.13.tar.gz -C runtime/vendor
```

Expected SHA-256:
`d6ae66276b565af9063597fda70683a89c7356290f5ac3961b794ee90ec50eea`.

Obtain MuJoCo 2.00 and its free legacy activation key from the
[official download](https://www.roboti.us/download.html) and
[license](https://www.roboti.us/license.html) pages, subject to their terms.
The current MuJoCo releases do not use this key, but are a different runtime.

```bash
curl --fail --location https://www.roboti.us/download/mujoco200_linux.zip -o runtime/downloads/mujoco200_linux.zip
sha256sum runtime/downloads/mujoco200_linux.zip
unzip runtime/downloads/mujoco200_linux.zip -d runtime/vendor
curl --fail --location https://www.roboti.us/file/mjkey.txt -o runtime/downloads/mjkey.txt
```

The MuJoCo ZIP SHA-256 must be
`ba8560040f6ca47dbd89e4731bc9e06080a99eba4583cda95cdedca802389153`.
Do not commit keys, binaries, vendor trees, or datasets into the NIDAR repository.

## 3. Configure And Check

The following explicit compatibility command recognizes only the pinned
source files. It adds the common Ubuntu NVIDIA EGL library location and updates
robosuite's `Iterable` import for Python 3.10. Unknown source files are rejected.
It does not change physics, controllers, lighting, cameras, or policy code.

```bash
python -m nidar_bc.legacy_compat \
  --mujoco-py-root runtime/vendor/mujoco-py-2.0.2.13 \
  --robosuite-root runtime/vendor/robosuite
export BC_RUNTIME="$(pwd)/runtime"
export MUJOCO_PY_MUJOCO_PATH="$BC_RUNTIME/vendor/mujoco200_linux"
export MUJOCO_PY_MJKEY_PATH="$BC_RUNTIME/downloads/mjkey.txt"
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$BC_RUNTIME/vendor/robomimic:$BC_RUNTIME/vendor/robosuite:$BC_RUNTIME/vendor/mujoco-py-2.0.2.13${PYTHONPATH:+:$PYTHONPATH}"
python -c "import mujoco_py, robosuite, robomimic; assert mujoco_py.functions.mj_version() == 200; print(mujoco_py.__version__, robosuite.__version__, robomimic.__version__)"
```

The first import compiles the extension in the vendor directory. Expected
versions are `2.0.2.13 1.2.0 0.1.0`. A successful import is not yet a rendering
test. Continue with `collect` or `rollout` in the [BC workflow](../README.md),
then inspect the saved video and trace. `--device cpu` controls the neural
networks; it does not disable the EGL rendering dependency.

GPU/CPU floating-point differences can alter a closed-loop trajectory. Compare
inputs and actions before interpreting a changed success outcome; this setup
does not promise bit-identical trajectories across devices.
