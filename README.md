# Trilith

[![Android 10+ ARM64](https://img.shields.io/badge/Android-10%2B%20ARM64-6366F1?style=flat-square&logo=android&logoColor=white)](#install)
[![Release](https://img.shields.io/github/v/release/Kryvanta/Trilith?style=flat-square)](https://github.com/Kryvanta/Trilith/releases)
[![License](https://img.shields.io/badge/License-AGPL--3.0-8B5CF6?style=flat-square)](LICENSE)

**Run a virtual Mac on Android.** Boots macOS Sequoia using an ARM64 JIT, virtual Mac hardware, and a Vulkan renderer, with on-screen trackpad/keyboard or external display output.

[Tiếng Việt](README.vi.md) - [Kryvanta](https://github.com/Kryvanta)

> **Experimental.** Verified to desktop on a Galaxy Z Flip5; login can be slow and some windows may render incorrectly.

| macOS Sequoia on Android | Virtual Mac config |
| --- | --- |
| ![macOS Sequoia running on Android via Trilith](docs/screenshots/macos-desktop.jpg) | ![Trilith VM config](docs/screenshots/config.jpg) |

## Highlights

- ARM64 JIT, software MMU, virtual Mac hardware, and Vulkan Metal-to-SPIR-V shader translation.
- Suspend/Resume snapshots, WebDAV file sharing, and 2-way clipboard sync.
- External display output and USB/Bluetooth mouse, keyboard, and virtual trackpad input.
- Experimental Metal GPU on Adreno 6xx/7xx through Ambrosia, reims-vgpu and Turnip ([details](docs/experimental-gpu.md)).

## Requirements

- 64-bit ARM (`arm64-v8a`) device with **Android 10+**, **8 GB+ RAM**, and **40+ GB** free storage.
- macOS and Apple boot ROM are not bundled; see [Apple SLA](https://www.apple.com/legal/sla/).

## Install

Download `Trilith-<version>.apk` from [Releases](https://github.com/Kryvanta/Trilith/releases).

Build from source (JDK 17 or 21, Android SDK 35, NDK `29.0.14206865`):

```bash
git clone https://github.com/Kryvanta/Trilith.git && cd Trilith
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

[AGPL-3.0](LICENSE) - Kryvanta
