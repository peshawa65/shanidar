# Research: a GPU inside the VM sandbox, for code jobs

**Scope.** This note covers **code jobs only** (Run Python, script plugins, Labs). On a volunteer's PC those must
run in a VM-level sandbox (see [isolation.md](isolation.md)). AI jobs are a separate question. They already get the
full GPU through the OS sandbox, because only Shanidar's pinned llama-server runs there. The question here is:
**can someone else's code reach the volunteer's GPU from inside a VM sandbox, and what isolation does that cost?**

Status: research, gathered 2026-12-22. Nothing here has been tried on our hardware. Points marked
**[unverified]** come from one source, or rest on our own reading rather than on a primary source.

## Summary

| Volunteer's PC | Path to a GPU for code in a VM sandbox | Vendors | Isolation cost | Verdict for now |
| --- | --- | --- | --- | --- |
| Windows | WSL2 GPU paravirtualization (`/dev/dxg`), which Docker Desktop's `--gpus` uses | NVIDIA through Docker (`--gpus`). AMD, Intel and NVIDIA through DirectML. | The guest talks to the **host** Windows GPU driver (WDDM) through the hypervisor. Driver bugs are reachable from the VM. | Possible for NVIDIA. Needs a decision on the driver attack surface. |
| Linux, NVIDIA | gVisor `nvproxy` (`runsc --nvproxy`) | NVIDIA only | An ioctl allowlist enforced by seccomp. gVisor itself says it is "much less effective" against bugs in the NVIDIA driver. | Possible, on supported drivers only. |
| Linux, NVIDIA or AMD | Kata Containers with VFIO passthrough (a whole GPU per VM) | NVIDIA documented; AMD only implied | Strong (IOMMU), but the host gives up the whole GPU. It needs IOMMU and host driver unbinding, which needs admin. | Not for volunteers' desktops. |
| Linux, AMD (ROCm) | gVisor: no `/dev/kfd` support found | none | — | No path found. |
| macOS (Apple silicon) | libkrun/krunkit virtio-gpu (Venus), or Red Hat's llama.cpp "API remoting" | Apple GPU | Venus forwards Vulkan calls to the host. Red Hat says API remoting "isn't multitenant safe". | Not for untrusted code yet. |

Bottom line: **no option gives untrusted code a GPU with VM-strength isolation on an ordinary volunteer's desktop
without admin rights.** Every option that keeps the GPU shared with the owner sends the guest's GPU calls to the
host GPU driver, which is the weakest link. Our recommendation: code jobs stay **CPU-only on volunteers' PCs**,
and GPU code jobs go to trusted PCs, until one of the paths below is tested and accepted. (Today's code doesn't
fully enforce that yet; see "What this means for Shanidar", point 1.)

## Windows: WSL2 GPU paravirtualization

- WSL2 exposes the GPU through `/dev/dxg`, "a kernel driver device that exposes the WDDM D3DKMT service layer
  to Linux user mode" ([DirectX blog][dx]). It appears in every WSL distro once the host has a suitable driver.
- CUDA in WSL uses the **Windows** driver, stubbed as `libcuda.so`. NVIDIA's guide says not to install a Linux
  NVIDIA driver inside WSL2 ([NVIDIA CUDA on WSL][nvwsl]).
- Microsoft requires Windows 11, or Windows 10 21H2 or later, plus the latest vendor driver. CUDA in Docker is
  documented for NVIDIA. DirectML (TensorFlow/PyTorch) is documented for "your AMD, Intel, or NVIDIA graphics card".
  With several GPUs, only one is available at a time ([Microsoft Learn][mswsl]).
- Docker Desktop: "GPU passthrough to Linux containers using `--gpus` ... is only available on Windows with the
  WSL 2 backend", on NVIDIA GPUs (GPU-PV) ([Docker docs][dockergpu]).
- AMD's ROCm also reaches the GPU inside WSL through `/dev/dxg` (ROCDXG) ([AMD ROCm on WSL][rocmwsl]).
  **[unverified]**: we have not checked which Radeon cards and drivers support this, or whether it works inside Docker.
- **Isolation.** The Docker container still runs in the WSL2 VM. The GPU, though, is reached through the
  hypervisor to the host's GPU kernel driver. A bug in that path could let code out of the VM.
  **[unverified]**: we found no Microsoft document that describes GPU-PV's security boundary for untrusted guests.
- Docker Desktop's VM is shared with everything else in Docker. Today our VM sandbox is "a container in Docker
  Desktop's VM". Adding `--gpus` changes no other flag (no network, read-only, limits).

## Linux: gVisor `nvproxy` (NVIDIA)

- "gVisor currently supports NVIDIA GPUs." Officially supported: T4, A100, A10G, L4 and H100. Others on the same
  microarchitecture (gVisor names RTX 3090 and RTX 4090) "will likely work" but are unsupported ([gVisor GPU][gvgpu]).
- It must be enabled with `runsc --nvproxy`. It exposes only `/dev/nvidiactl`, `/dev/nvidia-uvm` and
  `/dev/nvidia#`. The set of ioctls is "intentionally limited" and enforced with seccomp per driver version.
  By default the driver capabilities are only `compute` and `utility`.
- Drivers are pinned. `runsc nvproxy list-supported-drivers` lists them. An unsupported driver fails unless
  `--nvproxy-allow-unsupported-driver` is set; we would never set it. A volunteer on a newer or older driver
  therefore gets no GPU until gVisor supports that driver.
- gVisor says of its own limits: "There is no validation of things like DMA buffers", and it is "much less
  effective at mitigating vulnerabilities within the NVIDIA GPU drivers themselves". It also says users must
  update NVIDIA drivers in a timely manner.
- The KVM platform has caveats (`cudaMallocManaged()` is flaky, and dma-buf mmap is unsupported). systrap, the
  default platform, supports everything.
- **AMD/ROCm:** the page doesn't mention AMD, `/dev/kfd` or `/dev/dri`. ROCm always needs `/dev/kfd`
  ([AMD ROCm docker][rocmdocker]). **No gVisor path for AMD GPUs was found.** **[unverified]**: we haven't
  searched gVisor's issue tracker for an AMD proxy.

## Linux: Kata Containers with VFIO passthrough

- NVIDIA documents Kata with its GPU Operator ([NVIDIA GPU Operator + Kata][nvkata]). It requires IOMMU
  (`amd_iommu=on` or `intel_iommu=on`) and ACS, and the host's NVIDIA driver must be unbound from the GPU (VFIO
  manager). Multi-GPU and vGPU are not supported.
- The whole GPU goes to one VM. The owner's desktop loses that GPU for as long as the VM runs. That doesn't work
  on a single-GPU desktop someone is using, and changing kernel arguments and driver binding needs admin rights.
  Both conflict with our volunteer rules.
- Isolation is the strongest of all the options here: IOMMU-backed device assignment. It fits dedicated machines
  (a future trusted rack), not volunteers' desktops.
- **[unverified]** AMD under Kata: we found no AMD-specific Kata documentation. VFIO is vendor-neutral in
  principle, but AMD consumer GPUs have a history of reset problems under passthrough. That is not checked here.

## macOS (Apple silicon): libkrun / krunkit

- krunkit "runs GPU-accelerated VMs on macOS using Venus" ([libkrun][libkrun]). The guest's Mesa Vulkan driver
  serialises Vulkan calls (the Venus protocol) and sends them through virtio-gpu to the host
  ([Red Hat, June 2025][rh1]). Podman uses it when the machine provider is `libkrun`. Lima calls its krunkit
  backend experimental and requires macOS 14+ on Apple silicon ([Lima][lima]).
- Performance: Red Hat reports that Venus/Vulkan reached about "75–80% of the native performance" for llama.cpp.
  Their later **API remoting** (ggml calls forwarded to host Metal) is "mostly on par with native Metal", with token
  generation at about 95–96% of native on an M4 Pro ([Red Hat, Sept 2025][rh2]).
- **Isolation.** Red Hat says of API remoting: "this API remoting design isn't multitenant safe", and that it "does
  indeed breach part of the VM isolation". Its back-end library runs inside the hypervisor's address space.
  libkrun's README warns: "The VM boundary does not restrict host resources exposed through devices."
  **[unverified]**: Venus's own security boundary (virglrenderer on the host, parsing guest commands). We
  haven't read libkrun's `docs/security-model.md`.
- Our conclusion: Venus is plausible for **AI jobs** (which already have a GPU through the OS sandbox, so there's
  no gain), and **not acceptable for untrusted code** until its host-side surface has been reviewed.

## What this means for Shanidar

*Update, 1 January 2027: agents' code stays without a graphics card on volunteers' PCs. For other programs the volunteer decides, and it is off until
they say yes (`gpu_for_programs`). The worker on that PC checks it itself. The points below are from before that.*

1. **Today's code does NOT yet enforce this.** A batch job with `gpu: true` gets `--gpus all` wherever it runs. The
   scheduler only requires `docker_gpu` for it. So a script plugin whose settings ask for a GPU, run from an agent
   without Files, can land on a volunteer's Windows PC with Docker Desktop and an NVIDIA GPU. It then reaches the
   GPU through WSL2 GPU-PV (option 3 below), before anyone has decided to accept that path. Proposed fix, pending a
   decision: on a PC that is neither trusted nor the requester's own, refuse `needs_gpu` for jobs with
   `isolation: vm`. Code jobs on volunteers would then stay CPU-only, and GPU code would go to trusted or own PCs.
2. **First candidate to test:** Linux + gVisor `nvproxy` on a supported NVIDIA driver. It is the only option
   with a documented ioctl allowlist and no admin-only host changes beyond installing runsc. Before allowing it, we
   need an explicit allowlist of driver versions, a self-test (as for the OS sandbox), and owner opt-in.
3. **Second candidate:** Docker Desktop `--gpus` on Windows NVIDIA (WSL2 GPU-PV). It is easy, because it's
   already installed on many volunteers' PCs. But its security boundary is the WDDM driver path, which we found no
   documentation for. It needs a decision from the user before any code job gets a GPU this way.
4. **Not for volunteers:** Kata with VFIO (it needs admin rights and takes the whole GPU), macOS API remoting
   (not multitenant safe by its own authors' account), and AMD on Linux (no sandboxed path found).

## Sources

- [dx]: https://devblogs.microsoft.com/directx/directx-heart-linux/ (DirectX ❤ Linux, Microsoft, 2020)
- [nvwsl]: https://docs.nvidia.com/cuda/wsl-user-guide/index.html (CUDA on WSL User Guide, NVIDIA)
- [mswsl]: https://learn.microsoft.com/windows/wsl/tutorials/gpu-compute (GPU acceleration in WSL, Microsoft Learn)
- [dockergpu]: https://docs.docker.com/desktop/features/gpu/ (GPU support in Docker Desktop for Windows)
- [rocmwsl]: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html (ROCm on Radeon in WSL, AMD)
- [rocmdocker]: https://rocm.docs.amd.com/en/latest/install/docker-containers.html (Run ROCm Docker containers, AMD)
- [gvgpu]: https://gvisor.dev/docs/user_guide/gpu (GPU Support, gVisor)
- [nvkata]: https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-kata.html (GPU Operator with Kata Containers, NVIDIA)
- [libkrun]: https://github.com/containers/libkrun (libkrun README)
- [rh1]: https://developers.redhat.com/articles/2025/06/05/how-we-improved-ai-inference-macos-podman-containers (Red Hat Developer, 2025-06-05)
- [rh2]: https://developers.redhat.com/articles/2025/09/18/reach-native-speed-macos-llamacpp-container-inference (Red Hat Developer, 2025-09-18)
- [lima]: https://lima-vm.io/docs/config/vmtype/krunkit/ (Lima: krunkit VM type)

[dx]: https://devblogs.microsoft.com/directx/directx-heart-linux/
[nvwsl]: https://docs.nvidia.com/cuda/wsl-user-guide/index.html
[mswsl]: https://learn.microsoft.com/windows/wsl/tutorials/gpu-compute
[dockergpu]: https://docs.docker.com/desktop/features/gpu/
[rocmwsl]: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html
[rocmdocker]: https://rocm.docs.amd.com/en/latest/install/docker-containers.html
[gvgpu]: https://gvisor.dev/docs/user_guide/gpu
[nvkata]: https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-kata.html
[libkrun]: https://github.com/containers/libkrun
[rh1]: https://developers.redhat.com/articles/2025/06/05/how-we-improved-ai-inference-macos-podman-containers
[rh2]: https://developers.redhat.com/articles/2025/09/18/reach-native-speed-macos-llamacpp-container-inference
[lima]: https://lima-vm.io/docs/config/vmtype/krunkit/
