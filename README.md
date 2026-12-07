# Trilith

[![Android 10+ ARM64](https://img.shields.io/badge/Android-10%2B%20ARM64-6366F1?style=flat-square&logo=android&logoColor=white)](#install)
[![Release](https://img.shields.io/github/v/release/Kryvanta/Trilith?style=flat-square)](https://github.com/Kryvanta/Trilith/releases)
[![License](https://img.shields.io/badge/License-AGPL--3.0-8B5CF6?style=flat-square)](LICENSE)

**Run a virtual Mac on an Android phone.** Trilith boots macOS Sequoia using an ARM64 JIT, virtual Mac devices and a Vulkan renderer. Use the phone as a trackpad and keyboard, or connect a compatible external display.

[Tiếng Việt](README.vi.md) - Developed by [Kryvanta](https://github.com/Kryvanta) - See also: [iDesk](https://github.com/Kryvanta/iDesk), [Olyvexis](https://github.com/Kryvanta/Olyvexis), [Mirrovex](https://github.com/Kryvanta/Mirrovex)

> **Experimental.** Trilith boots to the desktop on a Galaxy Z Flip5. Login can be slow, and wallpaper and window contents can render incorrectly.

| macOS Sequoia on Android | Virtual Mac config |
| --- | --- |
| ![macOS Sequoia running on Android via Trilith](docs/screenshots/macos-desktop.jpg) | ![Trilith VM memory, CPU, and display config](docs/screenshots/config.jpg) |

## Features

- **Virtual Mac**: ARM64 JIT, software MMU and virtual Mac devices.
- **Graphics**: Metal-to-SPIR-V shader translation (`libair2spv.so`), Vulkan replay with persistent pipeline caching, and event-driven display/cursor presentation.
- **Input**: 1 ms virtual USB keyboard + Magic Trackpad 2 touch gestures, or Bluetooth / USB mouse and keyboard paired with Android.
- **Networking**: virtual Ethernet using the phone's Android connection (macOS Wi-Fi and Bluetooth radios are not implemented yet).
- **Shared folder & clipboard**: built-in WebDAV server at `http://10.0.2.4/` with in-app Android file import/export, 1-tap live clipboard LaunchAgent (`/.trilith/install`), ARM64 app installer (`/.trilith/install-app`), and guest optimization/disk-shrink scripts (`/.trilith/lighten`, `/.trilith/shrink`).
- **Sparse disk & thermal guard**: automatic zero-block hole punching for virtual disks, Eco/Balanced/Performance profiles, background idle CPU pause, 48 C thermal auto-pause guard, and 3-tier `Root -> Shizuku -> Non-Root` privileges (1-tap Phantom Process Killer disable, Doze whitelist, and Root `vm.max_map_count` / `renice` VM boost).
- **Guided installer**: opens directly on the **macOS** tab when no virtual Mac disk is installed yet, with preset sizing and free-space estimates.

## Before you install

- **Hardware**: 64-bit ARM phone on Android 10+ with required virtual CPU instructions (Trilith checks this on launch). 8 GB+ RAM recommended.
- **Storage**: 40+ GB free space (Apple IPSW downloads are 13-19 GB plus a sparse virtual Mac disk).
- **Power**: keep the phone charging during restore and long boots.
- **Known limits**: graphics output is experimental; WebDAV file sharing requires mounting `http://10.0.2.4/` in macOS Finder.

## External display

Connect the external display before starting macOS. Trilith uses the active mode reported by Android, up to 3840x2160, and keeps the saved mode for phone-only sessions. Reboot the virtual Mac to adopt a display connected during a session.

New virtual Macs default to two CPU cores to reduce sustained heat. Existing Macs keep their saved CPU setting; change it in **Config** and reboot the virtual Mac to apply it.

## Install recovery

Before starting a restore, check the free-space estimate on the **macOS** tab and keep the phone charging. If an IPSW is marked unverified or damaged, use **Delete** and retry the download; older downloads without a local checksum receipt must be downloaded again. If the checksum fails before VM creation, delete the download and retry. A local SHA-256 receipt detects changes after download but does not independently prove that the file came from Apple.

## Install

Download `Trilith-<version>.apk` from [Releases](https://github.com/Kryvanta/Trilith/releases) and install it on a 64-bit ARM phone running Android 10+.

To build from source (JDK 17 or 21, Android SDK 35 and NDK `29.0.14206865`):

```bash
git clone https://github.com/Kryvanta/Trilith.git && cd Trilith
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

The Galaxy Z Flip5 is the primary test device. Running a macOS guest also requires the ARM instructions exposed by its virtual CPU; Trilith verifies these before booting or downloading an installer. New virtual Macs use a RAM default based on the phone, and the launch warning accounts for available memory.

## Development

| Path | Role |
| --- | --- |
| `app/` | Android UI, input and Vulkan runtime |
| `engine/` | CPU, memory and virtual hardware |
| `gpu/` | Metal-to-SPIR-V shader compiler (`libair2spv.so`) |
| `tools/` | Build the LLVM SPIR-V SDK, fetch the boot ROM |

```bash
./gradlew :app:assembleDebug :app:lintDebug
```

- macOS, Apple's boot ROM and Apple's shaders are excluded from the repository. See [Apple's software license terms](https://www.apple.com/legal/sla/) before running macOS.
- Push a `v*` tag (for example `v0.1.3`) to build and publish a signed release APK via GitHub Actions.

[AGPL-3.0](LICENSE) - Kryvanta - Trilith is not affiliated with Apple, Google or any app developer.
