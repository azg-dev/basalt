# Glimmer and Nano, one RTX 5090 on k3s

Basalt v0.10.0, pinned `a4cfc94f798402d9895a55a68fdd3fafcc6ec429`. One pod, one GPU allocation, **one model resident at a time**. Kubernetes time-slicing is not needed. It cannot create two CUDA devices, isolate two VRAM halves, or reproduce capy-flash's two-device TP path. Basalt's router swaps by model alias; it does not keep two engines on the same card even if `max-loaded-models` is raised. This is a trial template, not an install, and does not replace a working QFN/Nano comparison or the old two-pod Qwen4 setup.

## Preflight after any live QFN/Nano trial is finished

- Use a separate namespace and a known maintenance window. Verify the specific k3s GPU node, NVIDIA RuntimeClass name, driver/runtime compatibility and the pass-through 5090 UUID, VRAM, actual guest `MemAvailable` and applicable container limits. If the node already advertises time-sliced capacity, do not modify the plugin. Ensure the card really is idle, including other namespaces and non-Kubernetes processes. A pod allocation does not enforce exclusive use on a time-sliced node. Do not drain or kill someone else's workload to start this lab.
- Keep `replicas: 0` during preparation. Set `kubernetes.io/hostname` to the verified value on the 5090 node and edit `runtimeClassName` only to the name already in use on the node. The `/var/lib/basalt-swap-lab/models` path must already exist on that node and be readable by uid 1000; use a dedicated path, never a production writable mount. The template doesn't install a plugin, create a Service/Ingress, touch host configs, download weights, or include a secret. Pod scratch, logs and cache are ephemeral. A restricted cluster may disallow hostPath; use an already approved read-only PVC instead, not a policy exemption.
- Build/import the tagged upstream Dockerfile as `basalt:0.10.0-swap-lab` on that node, or use a locally approved image for that exact revision and change the template reference. From this branch, verify the pinned base and unchanged Dockerfile, then build: `git merge-base --is-ancestor a4cfc94f798402d9895a55a68fdd3fafcc6ec429 HEAD`, `git diff --exit-code a4cfc94f798402d9895a55a68fdd3fafcc6ec429 -- Dockerfile`, `docker build -t basalt:0.10.0-swap-lab .`. On a k3s node with the standard bundled containerd, `docker save basalt:0.10.0-swap-lab | sudo k3s ctr images import -` and confirm image identity before running. The manifest uses Never pull and intentionally has no fallback image. No image was built here. The upstream [platform notes](https://github.com/jesdga95/basalt/blob/v0.10.0/docs/platforms.md) cover CUDA 13 and the driver.

## Exact packs (on the node, read-only in the pod)

| Alias | Pack and HF revision | Bytes | LFS SHA-256 |
| --- | --- | ---: | --- |
| `glimmer` | [Muse-Glimmer-1.5-30B-NVFP4.basalt](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt/tree/cc9927ff66a17699b784c3840ca2537e61a841d3), `cc9927ff66a17699b784c3840ca2537e61a841d3` | 19,307,681,408 | `81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e` |
| `nano` | [Mistral-5-Nano-Preview-MXFP4.basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/tree/3a5683425369909fd2b9cb48fb8793567c6e156b), `3a5683425369909fd2b9cb48fb8793567c6e156b` | 59,214,119,810 | `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200` |

Check licenses, storage and checksums before starting. The sizes above are disk bytes, not GPU allocation. [Stock Glimmer](https://github.com/jesdga95/basalt/blob/v0.10.0/docs/models/museglimmer.md) uses about 14.6 GiB of GPU weights before KV and other allocations. [Nano Preview](https://github.com/jesdga95/basalt/blob/v0.10.0/docs/models/mistral5.md) homes experts across host RAM and GPU and caches a subset in VRAM. Full routed-blob arithmetic is about 44.6 GiB before MTP (46.2 GiB with it), not a host allocation or minimum; measure memory and pinning in the guest, not the physical host's nominal RAM. `int8` in the config is the **KV format**, not a change to either pack.

## Start and stop only this lab

After review, apply the template only while it is still set to zero replicas. Use an approved, private regular file containing a single lab-only API key, keep access to the Kubernetes secret limited, and don't put the key in Git, shell history, logs or a public tunnel. The file supplies key bytes, not an environment variable containing the key. Run from this directory with `KEY_FILE` set to the local absolute path.

```sh
kubectl apply --dry-run=client -f k3s.yaml
kubectl apply -f k3s.yaml
kubectl -n basalt-swap-lab create secret generic basalt-swap-auth --from-file=api-key="$KEY_FILE"
# Only after confirming the right node and exclusive use for the lab window:
kubectl -n basalt-swap-lab scale deployment/basalt-swap --replicas=1
kubectl -n basalt-swap-lab rollout status deployment/basalt-swap
kubectl -n basalt-swap-lab logs deployment/basalt-swap
# Different terminal, keep this open; only this machine can use the tunnel:
kubectl -n basalt-swap-lab port-forward --address 127.0.0.1 deployment/basalt-swap 18091:8080
python3 smoke.py --key-file "$KEY_FILE"
```

The Deployment rollout and an open port are not model readiness checks. Expect actual alias-specific replies and logs showing `glimmer` → `nano` → `glimmer`, only one loaded model each time. Record cold load/swap duration, host RAM, cgroup headroom, swap and VRAM. Stop on wrong GPU/model, unexpected concurrent allocations, OOM, memory churn, unexplained CPU/file fallback, hash mismatch, or failed swap. Short successful replies do not establish long-context fit. The smoke reports swap-inclusive wall time for one exact-answer prompt, not a representative TTCR score.

To stop, close your port-forward, scale **only** `basalt-swap` to zero in `basalt-swap-lab`, and verify its pod and GPU processes are gone before returning the card. No production service is started or stopped by this kit. Keep any needed lab measurements elsewhere before scaling to zero; scratch/log volumes are not persistent.

## First comparison

Use the same benign tickets, worktree starting revision, tools and independent acceptance checks for three lanes: Glimmer only, Nano only, Glimmer then Nano with exactly one handoff. Pass the short brief/diff/checklist, never KV or cross-model hidden state; run harness steps one at a time, since the next alias can trigger a reload. Keep one session per model per ticket and no unattended real actions. Count objective passes first; record elapsed time from ticket submission to accepted output (including handoff, tool waits, retries, validation and swaps), tokens per model, and failed/timeouts separately. Alternate order across tickets, and don't infer an advantage from the smoke test. No multi-pod memory guarantee, GPU/cluster validation, binary image build or guest deployment here.

Offline: `PYTHONPATH=. python3 experiments/k3s-glimmer-nano-swap/check_manifest.py` from the repository root with Python 3.11+ and PyYAML. This checks YAML invariants and Basalt's tagged Python config parser without a binary. It is not Kubernetes schema/admission or engine validation. [Tagged router/config](https://github.com/jesdga95/basalt/blob/v0.10.0/docs/configuration/models.md) · [NVIDIA time-slicing](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html).

The client has separate synthetic fixtures: `python3 -m unittest discover -s experiments/k3s-glimmer-nano-swap -p 'test_smoke.py' -v`. They verify request order and that a wrong alias or answer stops the check. They don't load either model.
