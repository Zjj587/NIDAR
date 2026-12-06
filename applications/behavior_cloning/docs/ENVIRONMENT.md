# Environment And Acceptance

## Portable Policy Tools

Target Python 3.10 and the core versions in `requirements.txt`, including
PyTorch 2.8.0. Install a CPU or CUDA build appropriate to the machine. Checkpoint
loading requires the restricted loader available in PyTorch >=2.6 and refuses
an unsafe fallback. Installing dependencies is an explicit user action; imports
do not download weights, install packages or launch a simulator.

For frontend generation, use the public NIDAR checkout and its dependencies.
The expected model hashes are in `nidar_bc/frontend.py`. The adapter reuses the
public implementation instead of carrying another STN/IRNet fork.

## Legacy Simulator Adapter

The retained environment used MuJoCo 2.00, mujoco-py 2.0.2.13, robosuite 1.2.0
and robomimic 0.1.0, with Python 3.10 and PyTorch 2.8.0. The last three simulator
packages were local editable/vendor installations. Version labels alone do
not prove that an unmodified upstream installation is equivalent.

`requirements.txt` installs policy/preprocessing dependencies, not the simulator.
The simulator has a separate pinned setup guide. A modern `mujoco` or current robosuite
installation is not assumed to support the old XML, state ordering, camera and
controller interfaces. Do not silently substitute one and reuse historical
success rates. Simulator sources, binaries, keys and assets are obtained
upstream rather than bundled in this repository; compatibility patches are
applied locally by the explicit setup command.

For pinned source commits, acquisition commands and the Python/NVIDIA
compatibility fixes, follow [Legacy Lift Simulator](SIMULATOR.md). Policies can run on
CPU while the headless renderer uses EGL; these are separate requirements.

Before accepting a backend:

1. Resolve source HDF5 XML assets without owner-specific paths.
2. Load an initial state and confirm robot, target and four visible distractors.
3. Confirm metric depth, wrist/front cameras, 20 Hz and controller action units.
4. Replay a source demonstration with no per-step state reset and inspect it.
5. Compare the public frontend outputs and converted policy outputs to retained
   outputs on the same inputs using the matching runtime.
6. Run all controls on identical demo IDs, seeds and stopping rules; inspect
   both success and failure videos and the exported state/action traces.

The local tests cover data contracts, architecture, gradient isolation and
restricted-loading behavior. They are not a MuJoCo reproduction certificate.
The modern one-epoch checkpoint test is skipped, rather than marked passed,
when the running PyTorch lacks the restricted loader.
