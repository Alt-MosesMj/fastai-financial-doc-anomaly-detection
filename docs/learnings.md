# Engineering Log: What Actually Went Wrong

Every "production ready" ML project claims to be production ready until someone tries to run it somewhere other than where it was built. This log is the honest record of what broke while getting this one to actually work end-to-end — local CPU, Kaggle GPU, and Docker — and why, kept because the *why* is more reusable than the specific fix.

The throughline across almost all of it: **train/serve environment parity is not optional.** Every serious bug here was some version of "the environment that produced the artifact wasn't the environment that consumed it."

---

## 1. `fastcore`/`fastprogress`/`fasthtml` — a broken dependency chain on PyPI

**Symptom:** `AttributeError: 'list' object has no attribute 'starmap'`, deep inside `fastai/optimizer.py`, on the very first `vision_learner()` call.

**Root cause:** `pip install fastai` with no upper version bound resolved `fastcore` to its latest release, which had removed/relocated the `L.starmap` method fastai's optimizer code depends on. Separately, `fastprogress` (a real fastai dependency, just for progress bars) had grown a hard dependency on `fasthtml` — a full web framework, seemingly for a notebook-rendering feature — and that `fasthtml` version itself required a newer `fastcore` than the one that actually works, an internally inconsistent dependency graph on PyPI at the versions available on install day.

**Fix:** bisected `fastcore` versions by direct testing (`hasattr(L, 'starmap')`) down to the newest version where it still exists — `fastcore==1.13.10` — and pinned `fastprogress==1.1.5` to avoid the `fasthtml` pull-in entirely.

**Lesson:** "latest fastai" is not a stable install target. Wide-open version ranges (`fastai>=2.7.14` with no ceiling on transitive deps) are a liability for a framework with this much internal coupling between packages from the same maintainer group.

---

## 2. `WindowsPath` can't unpickle on Linux

**Symptom:** `NotImplementedError: cannot instantiate 'WindowsPath' on your system`, loading a model in the Linux Docker container that had been exported (trained) on Windows.

**Root cause:** FastAI's `Learner.export()` pickles live objects, including `pathlib.Path` instances embedded in the learner's state. Pickle stores the *concrete* class (`WindowsPath` or `PosixPath`), not the OS-abstracting `Path`. Unpickling on a different OS than the one that pickled it fails outright — `pathlib` refuses to instantiate the "wrong" concrete class for the current platform.

**Fix:** a context manager (`_cross_platform_path_patch` in `inference.py`) that temporarily aliases the foreign path class name to the native one during `load_learner()`, so the unpickler reconstructs a usable native path instead of crashing. Works symmetrically in both directions (Windows loading a Linux-trained model, or vice versa).

**Lesson:** this specific failure mode is common enough in the fastai community that it has a name (search "fastai WindowsPath PosixPath" — you'll find the same three-line fix independently reinvented many times). Any project that trains on one OS and serves on another needs this, full stop.

---

## 3. `Learner.predict()` reliably crashes; `get_preds()` doesn't

**Symptom:** calling `learn.predict(image)` on a single image silently killed the Python process (no traceback, exit code 3) on this machine's CPU/torch build.

**Root cause:** never fully root-caused at the `Learner.predict()` internals level — it's a convenience wrapper that does more work (decoding, activation, interpretation-adjacent bookkeeping) than the lower-level `get_preds()` path. What's certain is that `get_preds()` via a single-item `test_dl` — the exact same code path `evaluate.py` already used successfully — produced identical, correct results with no crash.

**Fix:** rewrote `DocumentAnomalyClassifier.predict()` to build a one-item `test_dl` and call `get_preds()` instead of `Learner.predict()`.

**Lesson:** when a "convenience" API and a "primitive" API in the same library produce different stability outcomes for the same computation, prefer the primitive — especially when you already have proof (via `evaluate.py`) that the primitive path works. This also happened to make the inference code path identical to the evaluation code path, which is good for its own reasons (one less thing that can silently diverge).

---

## 4. Docker's default `/dev/shm` breaks PyTorch's multiprocess DataLoader

**Symptom:** `RuntimeError: DataLoader worker (pid(s) N) exited unexpectedly`, only inside the Docker container, only on `/predict` (never on `/health`).

**Root cause:** PyTorch's DataLoader workers use shared memory (`/dev/shm`) to hand tensors back to the main process. Docker allocates a tiny `/dev/shm` (64MB) by default, and worker processes crash when they can't get what they need from it.

**Fix:** `num_workers=0` on the single-item `test_dl`. The "proper" fix people usually reach for is `docker run --shm-size=1g`, but that pushes a footgun onto every future deployer of the image who has to remember the flag. The better fix is structural: a synchronous single-image inference request has *nothing to gain* from multiprocess data loading in the first place — there's exactly one item, so `num_workers=0` (data loading happens in the main process) is both the fix and the objectively correct setting for this workload, not a workaround.

**Lesson:** default configs tuned for *training* (large batches, many workers, throughput-optimized) are frequently wrong defaults for *serving* (single item, latency-optimized). Don't inherit training-time settings into the serving path without re-deriving them for the new workload.

---

## 5. A segfault inside `fasttransform`, and the real root cause underneath it all

This is the one worth reading in full, because the eventual fix touched the whole project's dependency story.

**Symptom:** after fixing #4, `/predict` still crashed the *entire server process* — not a caught exception, `exit code 139` (SIGSEGV). `PYTHONFAULTHANDLER=1` pointed at `fastai/vision/core.py: PILImage.create`, called from deep inside `fasttransform`'s `TypeDispatch`/`compose_tfms` machinery, during the very first item of the very first batch.

**Investigation path** (each step ruling out one layer):
1. Plain `torchvision.models.resnet50` forward pass, no fastai involved → worked fine in the container. Not a torch/CPU/hardware issue.
2. `load_learner()` alone → worked fine. Not a pickling/path issue (already fixed in #2).
3. Passing a file path vs. a pre-opened `PIL.Image` → crashed identically either way. Not an input-type issue.
4. The **exact same container image**, serving the *old, locally-trained smoke model* (ResNet34, trained in this project's own pinned local venv) → worked perfectly. Only the *Kaggle-trained* model crashed.

Step 4 was the break. Two models, same code, same container — one works, one doesn't. The only real difference is *which environment produced the pickle*.

**Root cause:** `pyproject.toml` never declared a `dependencies` list. The Kaggle training notebook installs this project's code with `pip install git+https://github.com/.../repo.git` — which reads `pyproject.toml`, **not** `requirements.txt`. Since `pyproject.toml` had no pinned dependencies, that install silently used whatever `fastai`/`fastcore`/`fasttransform` versions Kaggle's base image already had — a completely different, uncontrolled version set from the one pinned in `requirements.txt` for local/Docker use (see problem #1: recall those pins exist precisely because unpinned versions are broken/incompatible with each other). The model was trained and pickled by one set of `fasttransform`/`fastcore` internals, then unpickled and *executed* — not just deserialized, but its `Transform`/`TypeDispatch` objects invoked — by a different, incompatible set. Pickled objects from libraries with this much internal C-adjacent state (type dispatch tables, compiled transform pipelines) are not guaranteed safe to run under a different version of the same library, even when the pickle *loads* without error. It loaded fine (per step 2) and only crashed on first *use*.

**Fix, attempt 1:** moved the pinned dependency list from `requirements.txt` into `pyproject.toml`'s `[project.dependencies]` (with `requirements.txt`/`requirements-dev.txt` reduced to `-e .` / `-e .[dev]`, so there's exactly one place dependencies are declared). Pinned `fastcore` and `fastprogress` — the two packages the *first* investigation (problem #1) had already identified as broken at their latest versions.

**This was not enough.** A full Kaggle retrain with that fix in place produced a model that **still segfaulted, at the exact same line**, on the exact same sample image that worked fine with the previous (broken) model. Same symptom, different model, so it wasn't a fluke or a leftover artifact — something was still mismatched.

**Root cause, corrected:** pinning only the two packages that had *already* caused a visible failure (problem #1) was treating the symptom, not the boundary. The actual rule is "anything that touches the pickled `Transform`/`PILImage` state must match exactly," which is a much bigger set than "the two packages that already broke once": `fasttransform` itself, and — easy to miss entirely — `plum-dispatch`, the multiple-dispatch library that's the real engine underneath `fasttransform`'s `TypeDispatch`/`compose_tfms` machinery seen in every one of these crash traces. Its name doesn't mention fastai anywhere, so it doesn't look like part of "the fastai stack" when you're pinning by association. `torch`, `torchvision`, `pillow`, and `numpy` are in the same boat: all open-ended (`>=X`) in the first fix, all silently satisfied by whatever newer versions Kaggle already had preinstalled (Kaggle ships torch preinstalled for GPU support out of the box, so `torch>=2.2` never triggers a fresh, pinned install there the way it does in a clean venv).

**Fix, attempt 2:** pinned the *entire* numerical/image/fastai stack to exact versions read directly off the local working venv (`pip freeze`): `fastai`, `fastcore`, `fastprogress`, `fasttransform`, `plum-dispatch`, `torch`, `torchvision`, `pillow`, `numpy`. Also added a version-verification cell to the Kaggle notebook, run immediately after `pip install`, that asserts every one of those exactly matches expectation and fails fast with a clear message (usually "restart the kernel") instead of letting a 10-epoch GPU training run complete before the mismatch surfaces at inference time.

**Lesson, corrected:** "pin the packages that broke" is a weaker, incomplete version of the real lesson. The actual boundary is: **anything reachable from the object graph that gets pickled must be version-identical between the process that pickles it and every process that unpickles and *executes* it** — not just the packages with fastai-sounding names, not just the ones that already threw a visible error once. If a library's objects carry compiled/dispatch/type-registry state (as `fasttransform` + `plum-dispatch` do), that boundary extends to *its* dependencies too, transitively. The cheap insurance is boring but complete: `pip freeze` the environment that actually produces a working artifact, and pin the full relevant subtree from that — not just the two names that happened to be in the first stack trace you saw. And verify the pin took effect *before* spending the expensive step (GPU training time) on it, not after.

---

## 6. Kaggle's dataset mount path isn't consistent

**Symptom:** `RuntimeError: No images found under /kaggle/input/sroie-datasetv2`, despite the dataset genuinely being attached.

**Root cause:** two separate issues stacked on top of each other. First, Kaggle's "Add Input" search surfaces both *datasets* and *notebooks* for the same query, and a same-named notebook (`urbikn/layoutlm-using-the-sroie-dataset`) got attached instead of the dataset — an easy mistake since the UI doesn't strongly distinguish resource types in search results. Second, even once the correct dataset was attached, this Kaggle environment mounted it at `/kaggle/input/datasets/urbikn/sroie-datasetv2`, not the classic `/kaggle/input/sroie-datasetv2` — the mount convention isn't stable across Kaggle environments/versions.

**Fix:** the notebook now searches `Path("/kaggle/input").rglob("sroie-datasetv2")` instead of hardcoding a path, so it finds the dataset regardless of which mount convention is in effect, and fails with a clear directory listing + actionable message if it's genuinely not attached.

**Lesson:** don't hardcode paths owned by a third-party platform whose internal conventions you don't control. Search for the thing you need by a property you *do* control (its name) instead of assuming where the platform put it.

---

## 7. The Docker image was 6.2GB for a CPU-only inference service

**Symptom:** not a bug exactly, but a real "production ready" defect — `pip install torch` with no index override pulls the full CUDA-enabled wheel, including several GB of `nvidia-*` packages (cuBLAS, cuDNN, NCCL, etc.), none of which do anything for a container that will only ever run CPU inference.

**Fix:** install `torch`/`torchvision` from `https://download.pytorch.org/whl/cpu` explicitly, before the rest of requirements — 6.22GB → 2.21GB.

**Lesson:** the default PyPI wheel selection for `torch` optimizes for "works everywhere," not "small." If you know your deployment target has no GPU, say so explicitly at install time — it's a one-line Dockerfile change with a 3x image size difference.

---

## Summary: one meta-lesson

Nothing in this list was a bug in *this project's own code* in the way that phrase usually implies — no off-by-one, no wrong formula, no failed test that pointed straight at a line to fix. Every single one was a mismatch at a boundary: OS boundary (#2), platform-default boundary (#4, #7), dependency-resolution boundary (#1, #5), or third-party-platform boundary (#6). The unit tests (mocked, fast, always green) never had a chance of catching any of these — they test that *this project's logic* is correct given a working model, which is a real and necessary thing to test, but a completely different claim from "this deploys correctly." The only way any of these surfaced was by actually running the full pipeline in each real target environment and refusing to call it done until a real request round-tripped successfully in each one.
