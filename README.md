# fly-cam-ai (Rust + YOLO11n ONNX + VLM Fallback on Fly.io)

Dịch vụ phân tích ảnh camera **2 tầng (Hybrid)** viết bằng **Rust**, triển khai trên **Fly.io** (vùng `sin` - Singapore) để giảm tải CPU/RAM cho máy chủ TrueNAS.

## Kiến trúc 2 tầng

1. **Tầng 1 — Rust + YOLO11n ONNX (`ort 2.0` + `ndarray`)**
   - Nhận ảnh storyboard 2×2 JPEG (`#1` cũ nhất → `#4` mới nhất) qua API chuẩn OpenAI `POST /v1/chat/completions` (tương thích trực tiếp với `cam-ai`).
   - Letterbox ảnh về `640×640`, chạy suy luận ONNX Runtime CPU trên server Fly.io, phân loại 80 lớp COCO và gán vùng `#1..#4`.
   - **Thoát nhanh (tốn 0 quota LLM):**
     - Không có đối tượng theo dõi (`WATCH_CLASSES`) → trả JSON `abnormal: false`, `severity: "normal"`.
     - Chỉ có thú cưng (`cat`, `dog`) hoặc lớp không nằm trong `ESCALATE_CLASSES` → trả JSON `abnormal: false`, không gọi Tầng 2.
2. **Tầng 2 — VLM xoay vòng nhiều key (tùy chọn)**
   - Chỉ kích hoạt khi phát hiện đối tượng cần phân tích hành vi (`person`, `motorcycle`, `car`, `bicycle`, `truck`), `ENABLE_TIER2=true`, và đã cấu hình `AI_KEYS`.
   - Ưu tiên provider: `Gemini (AIza...)` → `Groq (gsk_...)` → `OpenRouter (sk-or-...)` → `OpenAI`.
   - Tự động cooldown key khi lỗi (`401/403`: 3600s, `429` theo ngày/quota: 1800s, `429` burst: 90s, lỗi khác: 60s).
   - **Dự phòng an toàn:** Nếu chưa nhập `AI_KEYS` hoặc toàn bộ key Tầng 2 lỗi/hết quota, dịch vụ tự trả JSON tiếng Việt tổng hợp từ kết quả YOLO11n để không bao giờ mất cảnh báo.

## Các biến môi trường (tuỳ chỉnh qua `fly.toml` hoặc `fly secrets set`)

| Biến | Mặc định | Ý nghĩa |
|------|----------|---------|
| `API_AUTH_TOKEN` | _(trống = không khóa)_ | Bearer token bảo vệ `/v1/chat/completions` và `/api/detect` |
| `AI_KEYS` | _(trống)_ | JSON array hoặc chuỗi phân cách `,`/dòng chứa API key Gemini/Groq/OpenRouter/OpenAI |
| `ENABLE_TIER2` | `true` | Bật/tắt gọi VLM Tầng 2 |
| `YOLO_CONF` | `0.35` | Ngưỡng confidence tối thiểu YOLO11n |
| `YOLO_IOU` | `0.45` | Ngưỡng IoU cho NMS |
| `ORT_THREADS` | `2` | Số luồng CPU cho ONNX Runtime |
| `WATCH_CLASSES` | `person,bicycle,car,motorcycle,bus,truck,cat,dog` | Các lớp được ghi nhận ở Tầng 1 |
| `ESCALATE_CLASSES` | `person,motorcycle,car,bicycle,truck` | Các lớp được phép đẩy lên Tầng 2 |
| `MODEL_PATH` | `/app/models/yolo11n.onnx` | Đường dẫn model ONNX trong container |
| `PORT` | `8080` | Cổng HTTP server |

## Hướng dẫn deploy qua GitHub + Fly.io

### Bước 1: Tạo repo GitHub và push thư mục `fly-cam-ai`
Đưa toàn bộ nội dung trong thư mục này lên nhánh `main` của một repo GitHub mới (private hay public đều được).

```bash
cd fly-cam-ai
git init
git add .
git commit -m "Initial fly-cam-ai Rust YOLO11n service"
git branch -M main
git remote add origin https://github.com/<tai-khoan>/<ten-repo>.git
git push -u origin main
```

### Bước 2: Tạo app trên Fly.io & lấy `FLY_API_TOKEN`
Cài `flyctl` và đăng nhập (`fly auth login`), sau đó:

1. Sửa dòng `app = "homehub-cam-ai"` trong `fly.toml` thành tên app duy nhất của bạn (ví dụ `my-cam-ai-vn`).
2. Tạo app trên Fly.io:
   ```bash
   fly apps create <ten-app-duy-nhat>
   ```
3. Tạo deploy token:
   ```bash
   fly tokens create deploy -x 999999h
   ```
4. Vào GitHub Repo → **Settings → Secrets and variables → Actions → New repository secret**:
   - Name: `FLY_API_TOKEN`
   - Secret: dán token vừa tạo.

### Bước 3: Đặt secrets trên Fly.io
```bash
fly secrets set API_AUTH_TOKEN="<chuoi-bi-mat-tu-dat>"
```
*(**Không cần đặt `AI_KEYS` trên Fly.io nữa!** Home Hub tự động đồng bộ danh sách key AI đang bật sang `fly-cam-ai` qua `POST /api/sync_keys` và kèm trong mỗi request `/v1/chat/completions`. Bạn vẫn có thể đặt `AI_KEYS='[...]'` làm key dự phòng cố định nếu muốn.)*

### Bước 4: Deploy & kiểm tra
Mỗi lần push lên nhánh `main`, GitHub Actions (`.github/workflows/fly-deploy.yml`) sẽ tự chạy `flyctl deploy --remote-only`.

Kiểm tra sau khi deploy xong:
```bash
# 1. Health check (công khai, không cần token)
curl https://<ten-app-duy-nhat>.fly.dev/health

# 2. Test phát hiện vật thể từ 1 file ảnh JPEG bất kỳ
B64=$(base64 -w0 test.jpg)
curl -X POST "https://<ten-app-duy-nhat>.fly.dev/api/detect" \
  -H "Authorization: Bearer <chuoi-bi-mat-tu-dat>" \
  -H "Content-Type: application/json" \
  -d "{\"image_base64\":\"$B64\"}"
```

### Bước 5: Kết nối vào `cam-ai` trên TrueNAS
Trong cấu hình `ai` của `cam-ai`:
- `base_url`: `https://<ten-app-duy-nhat>.fly.dev/v1`
- `api_key`: `<chuoi-bi-mat-tu-dat>` (chính là `API_AUTH_TOKEN`)
- `model`: `auto-vision`
- `timeout_sec`: `45` (vì Fly.io dùng `auto_stop_machines = "stop"`, lần gọi đầu sau khi ngủ sẽ mất vài giây khởi động lại).

> Mẹo: Khi deploy xong, bạn có thể gửi lại URL `https://<ten-app-duy-nhat>.fly.dev/v1` (kèm xác nhận) để tích hợp trực tiếp vào `cam-ai` / `Home Hub` trên TrueNAS.

## Lưu ý Build
Không build Rust/Docker trên ổ `C:` nếu dung lượng trống thấp — để GitHub Actions và trình build từ xa (`--remote-only`) của Fly.io biên dịch hoàn toàn trên cloud.
