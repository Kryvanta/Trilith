# Trilith

**Chạy máy ảo Mac trên điện thoại Android.** Trilith khởi động macOS Sequoia bằng bộ dịch JIT ARM64, thiết bị Mac ảo và trình dựng hình Vulkan. Điện thoại có thể làm trackpad và bàn phím, hoặc kết nối với màn hình ngoài tương thích.

[English](README.md) · Phát triển bởi **Kryvanta** · Xem thêm [iDesk](https://github.com/Kryvanta/iDesk) cho iPhone và iPad, và [Olyvexis](https://github.com/Kryvanta/Olyvexis) cho chế độ desktop trên Android.

> **Thử nghiệm.** Trilith khởi động được vào desktop trên Galaxy Z Flip5. Đăng nhập còn chậm, hình nền và nội dung cửa sổ có lúc hiển thị sai.

| macOS Sequoia trên Android | Cấu hình máy ảo |
| --- | --- |
| ![macOS Sequoia chạy trên Android bằng Trilith](docs/screenshots/macos-desktop.jpg) | ![Màn hình cấu hình RAM, CPU và độ phân giải của Trilith](docs/screenshots/config.jpg) |

## Trước khi cài đặt

- **Phần cứng**: điện thoại ARM 64-bit chạy Android 10+ hỗ trợ các tập lệnh CPU ảo cần thiết (Trilith tự kiểm tra khi mở app). Khuyến nghị RAM từ 8 GB trở lên.
- **Dung lượng**: trống từ 40 GB trở lên (bộ cài IPSW của Apple nặng 13-19 GB kèm đĩa ảo macOS).
- **Nguồn điện**: cắm sạc trong lúc tải, khôi phục và khởi động lần đầu.
- **Giới hạn hiện tại**: đồ họa đang ở mức thử nghiệm; chưa hỗ trợ chia sẻ tệp hay đồng bộ clipboard giữa Android và macOS.

## Tính năng

- **Máy ảo Mac** với bộ dịch JIT ARM64, MMU phần mềm và thiết bị Mac ảo.
- **Đồ họa** dịch shader Metal sang SPIR-V và chạy lệnh đồ họa trên Vulkan.
- **Điều khiển** bằng màn hình cảm ứng, bàn phím trên điện thoại hoặc chuột và bàn phím đã ghép với Android.
- **Kết nối mạng** qua Ethernet ảo dùng đường truyền của Android. Radio Wi-Fi và Bluetooth trong macOS chưa được triển khai.

Trilith hiện chưa hỗ trợ chia sẻ tệp hoặc đồng bộ clipboard giữa Android và máy Mac ảo.

## Màn hình ngoài

Kết nối màn hình ngoài trước khi khởi động macOS. Trilith dùng chế độ đang hoạt động do Android báo, trong giới hạn 3840×2160, và giữ cấu hình đã lưu cho phiên chỉ dùng điện thoại. Nếu cắm màn hình giữa phiên, khởi động lại máy ảo để đổi độ phân giải.

Máy Mac ảo mới mặc định dùng hai lõi CPU để giảm nhiệt khi chạy lâu. Máy đã tạo giữ thiết lập CPU hiện có; có thể đổi trong Settings rồi khởi động lại máy ảo để áp dụng.

## Khôi phục khi cài đặt lỗi

Trước khi khôi phục macOS, kiểm tra dung lượng trống ước tính trên trang Install và cắm sạc điện thoại. Nếu IPSW báo chưa kiểm chứng hoặc bị hỏng, bấm **Delete** rồi tải lại; file đã tải bằng bản cũ không có biên nhận checksum cục bộ cũng cần tải lại. Nếu checksum sai trước khi tạo máy ảo, xóa bản tải và thử lại. Biên nhận SHA-256 cục bộ phát hiện file thay đổi sau khi tải nhưng không tự chứng minh file đến từ Apple.

## Build và cài đặt

Cần JDK 17, Android SDK 35 và NDK `29.0.14206865`. Ứng dụng yêu cầu thiết bị ARM 64-bit chạy Android 10 trở lên. Galaxy Z Flip5 là thiết bị kiểm thử chính.

Máy ảo macOS còn cần các tập lệnh ARM mà CPU ảo công bố. Trilith kiểm tra các tập lệnh này trước khi khởi động hoặc tải bộ cài. Máy ảo mới chọn RAM mặc định theo điện thoại, và cảnh báo lúc khởi động tính cả bộ nhớ hiện còn trống.

```bash
git clone https://github.com/Kryvanta/Trilith.git
cd Trilith
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## Phát triển

| Thư mục | Vai trò |
| --- | --- |
| `app/` | Giao diện Android, điều khiển và đồ họa Vulkan |
| `engine/` | CPU, bộ nhớ và phần cứng ảo |
| `gpu/` | Trình dịch shader Metal sang SPIR-V (`libair2spv.so`) |
| `tools/` | Dựng SDK LLVM SPIR-V, tải boot ROM |

Kho mã nguồn không chứa macOS, ROM khởi động hay shader của Apple. Xem [điều khoản phần mềm của Apple](https://www.apple.com/legal/sla/) trước khi sử dụng macOS.

[AGPL-3.0](LICENSE) · © Kryvanta · Trilith không liên quan tới Apple, Google hay nhà phát triển app nào.
