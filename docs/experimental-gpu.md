# Experimental GPU (reims-vgpu)

Trilith can boot a Mac through [Ambrosia](https://github.com/steelbrain/ambrosia) instead of AVPBooter and give it
[reims-vgpu](https://github.com/steelbrain/reims-vgpu)'s paravirtual GPU. macOS then draws with Metal on the phone's
GPU: reims-vgpu translates Metal to Vulkan (metal2vulkan) and runs it on Mesa's Turnip driver. Turn it on per Mac
under Config > System > Experimental GPU; it applies from the next start.

## Requirements and limits

- An Adreno 6xx or 7xx GPU. Turnip drives no other GPU, and Qualcomm's own driver lacks what reims-vgpu needs
  (`shaderInt64`). Elsewhere the setting is hidden and the Mac boots through AVPBooter.
- Verified on a Galaxy Z Flip5 (Adreno 740) up to macOS Sequoia's Setup Assistant, with the hardware cursor.
- A Mac started this way cannot be saved for resume: a resume always rebuilds AVPBooter's layout.
- The first boot builds reims-vgpu's shader cache and takes a few minutes.

## How it fits together

| Part | Where | License |
| --- | --- | --- |
| The device on the PCIe bus, MSI-X, frame read-back with the cursor | `engine/devices/reims_gfx.c`, `pcie.c` | AGPL-3.0 |
| Ambrosia's memory layout (RAM at 4 GiB), its bundle at 512 MiB | `engine/devices/vmapple.c`, `engine/host/vm.c` | AGPL-3.0 |
| Setting, firmware placement, library setup | `MacConfig.kt`, `MacService.kt`, `trilith_jni.c` | AGPL-3.0 |
| `libreims_vgpu.so`, `libreims_vgpu_compile.so` (the compile helper) | reims-vgpu | GPL-2.0-or-later OR LGPL-3.0-or-later |
| `Ambrosia.bin`; `Ambrosia.cpio` with Graft, ReimsGraphics and RgfxGate | Ambrosia, reims-vgpu | GPL-2.0-or-later OR LGPL-3.0-or-later |
| `libvulkan_freedreno.so` (Turnip) | Mesa | MIT |
| `libidroid_vulkan.so`, the Vulkan loader that loads Turnip | iDroid | GPL-3.0-or-later |
| `libmain_hook.so`, `libhook_impl.so`, `libfile_redirect_hook.so`, `libgsl_alloc_hook.so` | libadrenotools | BSD-2-Clause |

The APK carries each license under `assets/licenses`.

## Building

`tools/build_reims_deps.sh` builds every part above from pinned revisions (listed in the script) on a Mac with the
Android NDK, rustup and Homebrew's `bison` and `flex`, applying `tools/reims/reims-vgpu-helper-path.patch`, which
lets reims-vgpu find its compile helper inside an app. Then pack them into the APK:

```bash
tools/build_reims_deps.sh                      # into scratch/reims
./gradlew :app:assembleRelease -Preims=$PWD/scratch/reims
```

Without `-Preims` the app is built without the experimental GPU. The bundle's boot arguments include `keepsyms=1`:
without it Graft refuses to start ("anchor symbol missing").

For development, `Ambrosia.bin` and `Ambrosia.cpio` copied to the app's shared folder
(`/sdcard/Android/data/dev.kryvanta.trilith/files/`) replace the packaged ones while the setting is on.
