# Trilith

[![Android 10+ ARM64](https://img.shields.io/badge/Android-10%2B%20ARM64-6366F1?style=flat-square&logo=android&logoColor=white)](#cài-đặt)
[![Release](https://img.shields.io/github/v/release/Kryvanta/Trilith?style=flat-square)](https://github.com/Kryvanta/Trilith/releases)
[![License](https://img.shields.io/badge/License-AGPL--3.0-8B5CF6?style=flat-square)](LICENSE)

**Chạy máy ảo Mac trên điện thoại Android.** Trilith khởi động macOS Sequoia bằng bộ dịch JIT ARM64, thiết bị Mac ảo và trình dựng hình Vulkan. Điện thoại có thể làm trackpad và bàn phím, hoặc kết nối với màn hình ngoài tương thích.

[English](README.md) - Phát triển bởi [Kryvanta](https://github.com/Kryvanta) - Xem thêm: [iDesk](https://github.com/Kryvanta/iDesk), [Olyvexis](https://github.com/Kryvanta/Olyvexis), [Mirrovex](https://github.com/Kryvanta/Mirrovex)

> **Thử nghiệm.** Trilith khởi động được vào desktop trên Galaxy Z Flip5. Đăng nhập còn chậm, hình nền và nội dung cửa sổ có lúc hiển thị sai.

| macOS Sequoia trên Android | Cấu hình máy ảo |
| --- | --- |
| ![macOS Sequoia chạy trên Android bằng Trilith](docs/screenshots/macos-desktop.jpg) | ![Màn hình cấu hình RAM, CPU và độ phân giải của Trilith](docs/screenshots/config.jpg) |

## Tính năng

- **Máy ảo Mac**: bộ dịch JIT ARM64, MMU phần mềm và thiết bị Mac ảo.
- **Đồ họa**: dịch shader Metal sang SPIR-V (`libair2spv.so`), chạy lệnh đồ họa trên Vulkan có lưu cache pipeline và cập nhật khung hình/con trỏ theo sự kiện.
- **Điều khiển**: bàn phím USB ảo 1 ms + cử chỉ Magic Trackpad 2 trên màn hình, hoặc chuột và bàn phím Bluetooth / USB đã ghép với Android.
- **Kết nối mạng**: Ethernet ảo dùng đường truyền của Android (Wi-Fi và Bluetooth trong macOS chưa được triển khai).
- **Thư mục chung & clipboard**: máy chủ WebDAV tích hợp tại `http://10.0.2.4/` kèm trình quản lý tệp trên Android, LaunchAgent đồng bộ clipboard hai chiều 1 chạm (`/.trilith/install`), bộ cài app ARM64 (`/.trilith/install-app`) và các script tối ưu / thu gọn đĩa ảo (`/.trilith/lighten`, `/.trilith/shrink`).
- **Đĩa thưa & bảo vệ nhiệt**: tự động thu hồi block toàn số 0 (`F_PUNCHHOLE`) cho đĩa ảo, 3 cấu hình Eco, Balanced, Performance, tự tạm dừng khi chạy nền, bảo vệ quá nhiệt ở 48 C, và đặc quyền 3 tầng `Root -> Shizuku -> Non-Root` (tắt Phantom Process Killer 1 chạm, whitelist pin và tự tối ưu `vm.max_map_count` / `renice` khi có Root).
- **Trình cài đặt có hướng dẫn**: tự mở thẳng tab **macOS** khi chưa có bộ cài macOS, kèm cấu hình gợi ý và ước tính dung lượng trống.

## Trước khi cài đặt

- **Phần cứng**: điện thoại ARM 64-bit chạy Android 10+ hỗ trợ các tập lệnh CPU ảo cần thiết (Trilith tự kiểm tra khi mở app). Khuyến nghị RAM từ 8 GB trở lên.
- **Dung lượng**: trống từ 40 GB trở lên (bộ cài IPSW của Apple nặng 13-19 GB kèm đĩa ảo macOS).
- **Nguồn điện**: cắm sạc trong lúc tải, khôi phục và khởi động lần đầu.
- **Giới hạn hiện tại**: đồ họa đang ở mức thử nghiệm; cần kết nối ổ mạng `http://10.0.2.4/` trong Finder macOS để dùng thư mục chia sẻ.

## Màn hình ngoài

Kết nối màn hình ngoài trước khi khởi động macOS. Trilith dùng chế độ đang hoạt động do Android báo, trong giới hạn 3840x2160, và giữ cấu hình đã lưu cho phiên chỉ dùng điện thoại. Nếu cắm màn hình giữa phiên, khởi động lại máy ảo để đổi độ phân giải.

Máy Mac ảo mới mặc định dùng hai lõi CPU để giảm nhiệt khi chạy lâu. Máy đã tạo giữ thiết lập CPU hiện có; có thể đổi trong **Cấu hình** rồi khởi động lại máy ảo để áp dụng.

## Khôi phục khi cài đặt lỗi

Trước khi khôi phục macOS, kiểm tra dung lượng trống ước tính trên tab **macOS** và cắm sạc điện thoại. Nếu IPSW báo chưa kiểm chứng hoặc bị hỏng, bấm **Xóa** rồi tải lại; file đã tải bằng bản cũ không có biên nhận checksum cục bộ cũng cần tải lại. Nếu checksum sai trước khi tạo máy ảo, xóa bản tải và thử lại. Biên nhận SHA-256 cục bộ phát hiện file thay đổi sau khi tải nhưng không tự chứng minh file đến từ Apple.

## Cài đặt

Tải `Trilith-<phiên bản>.apk` tại [Releases](https://github.com/Kryvanta/Trilith/releases) và cài trên thiết bị ARM 64-bit chạy Android 10+.

Build từ mã nguồn (JDK 17 hoặc 21, Android SDK 35 và NDK `29.0.14206865`):

```bash
git clone https://github.com/Kryvanta/Trilith.git && cd Trilith
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Galaxy Z Flip5 là thiết bị kiểm thử chính. Máy ảo macOS còn cần các tập lệnh ARM mà CPU ảo công bố; Trilith kiểm tra các tập lệnh này trước khi khởi động hoặc tải bộ cài. Máy ảo mới chọn RAM mặc định theo điện thoại, và cảnh báo lúc khởi động tính cả bộ nhớ hiện còn trống.

## Phát triển

| Thư mục | Vai trò |
| --- | --- |
| `app/` | Giao diện Android, điều khiển và đồ họa Vulkan |
| `engine/` | CPU, bộ nhớ và phần cứng ảo |
| `gpu/` | Trình dịch shader Metal sang SPIR-V (`libair2spv.so`) |
| `tools/` | Dựng SDK LLVM SPIR-V, tải boot ROM |

```bash
./gradlew :app:assembleDebug :app:lintDebug
```

- Kho mã nguồn không chứa macOS, ROM khởi động hay shader của Apple. Xem [điều khoản phần mềm của Apple](https://www.apple.com/legal/sla/) trước khi sử dụng macOS.
- Đẩy tag `v*` (ví dụ `v0.1.3`) để GitHub Actions tự build và phát hành APK đã ký.

[AGPL-3.0](LICENSE) - Kryvanta - Trilith không liên quan tới Apple, Google hay nhà phát triển app nào.
