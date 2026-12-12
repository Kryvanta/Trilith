# Trilith

[![Android 10+ ARM64](https://img.shields.io/badge/Android-10%2B%20ARM64-6366F1?style=flat-square&logo=android&logoColor=white)](#cài-đặt)
[![Release](https://img.shields.io/github/v/release/Kryvanta/Trilith?style=flat-square)](https://github.com/Kryvanta/Trilith/releases)
[![License](https://img.shields.io/badge/License-AGPL--3.0-8B5CF6?style=flat-square)](LICENSE)

**Chạy Virtual Mac trên Android.** Boot macOS Sequoia bằng ARM64 JIT, virtual Mac hardware và Vulkan renderer, hỗ trợ trackpad trên màn hình hoặc xuất màn hình ngoài.

[English](README.md) - [Kryvanta](https://github.com/Kryvanta)

> **Thử nghiệm.** Đã boot vào desktop trên Galaxy Z Flip5; bước login còn chậm và một số cửa sổ có thể render chưa đúng.

| macOS Sequoia on Android | Virtual Mac config |
| --- | --- |
| ![macOS Sequoia running on Android via Trilith](docs/screenshots/macos-desktop.jpg) | ![Trilith VM config](docs/screenshots/config.jpg) |

## Tổng quan

- ARM64 JIT, software MMU, virtual Mac hardware và Vulkan Metal-to-SPIR-V shader translation.
- Suspend/Resume snapshots, WebDAV file sharing và clipboard sync 2 chiều.
- Xuất màn hình ngoài và hỗ trợ chuột/bàn phím USB/Bluetooth, virtual trackpad.
- GPU Metal thử nghiệm trên Adreno 6xx/7xx qua Ambrosia, reims-vgpu và Turnip ([chi tiết](docs/experimental-gpu.md)).

## Yêu cầu

- Thiết bị ARM 64-bit (`arm64-v8a`) chạy **Android 10+**, **8 GB+ RAM** và trống **40+ GB**.
- Không đi kèm macOS hay Apple boot ROM; xem [Apple SLA](https://www.apple.com/legal/sla/).

## Cài đặt

Tải `Trilith-<version>.apk` tại [Releases](https://github.com/Kryvanta/Trilith/releases).

Build từ source (JDK 17 hoặc 21, Android SDK 35, NDK `29.0.14206865`):

```bash
git clone https://github.com/Kryvanta/Trilith.git && cd Trilith
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

[AGPL-3.0](LICENSE) - Kryvanta
