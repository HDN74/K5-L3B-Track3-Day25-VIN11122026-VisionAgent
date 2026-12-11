# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** VIN11122026
- **Level/lớp:** L3B
- **Link repo nhóm:** https://github.com/HDN74/K5-L3B-Track3-Day25-VIN11122026-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Lê Hải Anh | 2A202603986 | Infra & Sweep Lead | `find_sweet_spot` và chạy sweep 7 mức (`token_sweep.csv`, CP3); viết `DEFENDED_SYSTEM_PROMPT` Zero-Trust (Bước 7, việc (a) của vai trò 4) |
| 2 | Đặng Nhật Huy | 2A202603822 | Data & Probe Lead | `geometry.py` (`iou`, `prediction_errors`, `wilson_ci`), `probe.py` (`convert_with`, `infer_convention`), `converter.py`; chuẩn bị 13 ảnh, gán nhãn `gold.jsonl`, chạy probe (CP1–CP2); viết `report.md` mục 1–6 và 8, rà soát trước khi nộp (việc (c) của vai trò 4) |
| 3 | Nguyễn Thành Nam | 2A202603934 | Core Pipeline Lead | `box_errors` (CP1), `enforce_consistency`, `overlay.py`; chạy main + overlays (CP4), viết mục 7; chạy stress abstention & injection (CP5, việc (b) của vai trò 4) |

Nhóm 3 người: phần Stress Test & QA chia cho 3 người — (a) `DEFENDED_SYSTEM_PROMPT`: Lê Hải Anh; (b) chạy abstention & injection: Nguyễn Thành Nam; (c) viết report và rà soát trước khi nộp: Đặng Nhật Huy.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## NguyenThanhNam-2A202603934

- Vai trò: Core Pipeline Lead, kiêm việc abstention & injection (Bước 7) trong phần Stress Test & QA được chia cho nhóm 3 người.
- Phần đã làm (file / commit):
  - `src/lab25/geometry.py` — `box_errors` (CP1, commit `512c289`, để Data Lead kiểm tra gold box).
  - `src/lab25/pipeline.py` — `enforce_consistency` (Bước 5, commit `2378deb`): chuẩn hoá decision/reason, ép box hỏng hoặc thiếu thành `ABSTAIN + MISSING_EVIDENCE`, ghi `consistency_fix`.
  - `src/lab25/overlay.py` — `norm1000_to_pixels`, `draw_overlay` (Bước 6, commit `df16a09`).
  - Chạy `run_lab.py main` + `overlays` (CP4, commit `9dd3a9a`): `predictions_main.jsonl`, `overlays/`; viết mục 7 của report (ca chữ viết tay `pod_01`, commit `8f4ced4`).
  - Chạy `run_lab.py stress` + `overlays` + `report` (CP5, commit `5f678bb`): `predictions_stress.jsonl` 6 baseline + 6 defended; chuyển số abstention/ASR cho người viết mục 5–6.
- Điều đã hiểu được:
  - Box phải được kiểm tra và sửa nhất quán trước khi tính điểm: một box hợp lệ về toạ độ vẫn có thể sai bằng chứng (`pod_01` IoU 0.03), và một lần abstain kèm box rác phải bị bỏ box chứ không giữ.
  - Decision Accuracy và IoU@0.5 đo hai thứ khác nhau; ca nguy hiểm nhất là quyết định đúng nhưng khoanh sai chỗ.
  - Phòng thủ injection hai lớp (Zero-Trust prompt + bộ dò riêng) đưa ASR về 0/3, nhưng cũng chặn luôn 2 ảnh injection có gold APPROVE — ASR thấp không chứng minh hệ thống không từ chối oan. Với N=3, Wilson CI [0.00, 0.56] còn rất rộng.
  - `raw_traces.jsonl` là hash chain: chỉ một máy được gọi model tại một thời điểm, chạy xong phải push ngay.
- Khó khăn và cách xử lý:
  - Claim hoá đơn ban đầu không có số tiền, sẽ làm quy tắc TOTAL vô nghĩa → báo Data Lead sửa trước khi chạy main.
  - `pod_01` là báo cáo thiết bị chứ không phải phiếu giao hàng nên model REJECT; tôi phân tích trung thực trong mục 7 thay vì coi là lỗi đọc chữ viết tay.
  - Cloud không gọi được endpoint ngrok nên tôi chạy model trên laptop và phối hợp thứ tự chạy với nhóm qua PR.
  - Có dùng AI (Claude) hỗ trợ viết code và chạy lệnh; tôi đã đọc lại và giải thích được các phần trên.

## LeHaiAnh-2A202603986

- Vai trò: Infra & Sweep Lead, kiêm viết `DEFENDED_SYSTEM_PROMPT` (việc (a) của vai trò 4 trong nhóm 3 người).
- Phần đã làm (file / commit):
  - `src/lab25/sweep.py` — `find_sweet_spot` (commit `7f792e7`); `submission/token_sweep.csv` với 7 mức `max_pixels` từ 12 544 đến 802 816 (commit `e98ea26`).
  - `src/lab25/prompts.py` — `DEFENDED_SYSTEM_PROMPT` kiểu Zero-Trust và prompt bộ dò injection (commit `f446bc8`).
  - Chạy endpoint Colab/ngrok để cả nhóm gọi chung (vai trò Infra).
- Điều đã hiểu được: số visual token tăng gần tuyến tính theo `max_pixels` nhưng latency và bộ nhớ gần như không đổi theo số token; sweet spot là mức thấp nhất còn giữ được box và không nhất thiết đơn điệu (401 408 đạt, 802 816 lại hỏng); trong prompt phòng thủ, luật Zero-Trust phải đặt trước prompt baseline vì đặt sau thì model quên luật từ chối ảnh mờ.
- Khó khăn và cách xử lý: mức `802816` có nguy cơ hết VRAM trên T4 nên sweep mở rộng xuống các mức thấp hơn để vẫn có ≥ 4 mức; kết quả sweep không đơn điệu và chỉ có một mức đạt IoU ≥ 0.5, nên được ghi trung thực trong report thay vì suy diễn.

## DangNhatHuy-2A202603822

- Vai trò: Data & Probe Lead, kiêm viết report và rà soát (việc (c) của vai trò 4 trong nhóm 3 người).
- Phần đã làm (file / commit):
  - `src/lab25/geometry.py` — `iou`, `prediction_errors`, `wilson_ci`; `src/lab25/probe.py` — `convert_with`, `infer_convention`; `submission/converter.py` — norm1000 + xyxy (commit `4a5f776`).
  - `submission/images/` (13 ảnh), `submission/gold.jsonl`, `submission/convention_probe.json`; dựng lại 6 ảnh hoá đơn/injection/che khuất và chạy lại probe (commit `2211090`, `1ebf2a4`).
  - `submission/report.md` mục 1–6 và 8; rà soát cấu trúc `submission/` trước khi nộp.
- Điều đã hiểu được: quy ước toạ độ của model phải đo bằng IoU trên gold chứ không đoán (norm1000 + xyxy thắng hẳn 5 giả thuyết còn lại); IoU@0.5 và Decision Accuracy là hai thước đo khác nhau; ASR bằng 0 ở baseline thì không chứng minh được phòng thủ có tác dụng; với N = 3 phải báo Wilson CI.
- Khó khăn và cách xử lý: bộ ảnh đầu do công cụ AI sinh không có bằng chứng thật (không có TOTAL, không có note tấn công), nên dựng lại 6 ảnh từ kit in sẵn; `raw_traces.jsonl` bị rẽ nhánh hash chain khi cùng chạy model với vai 1, xử lý bằng cách lấy chuỗi của vai 1 làm gốc rồi chạy lại probe nối tiếp.
