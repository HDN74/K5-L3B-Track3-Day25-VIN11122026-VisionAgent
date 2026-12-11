# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** TODO (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** TODO (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** TODO

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | TODO | TODO | Infra & Sweep Lead | TODO |
| 2 | TODO | TODO | Data & Probe Lead | TODO |
| 3 | Nguyễn Thành Nam | 2A202603934 | Core Pipeline Lead | `box_errors` (CP1), `enforce_consistency`, `overlay.py`; chạy main + overlays (CP4), viết mục 7; chạy stress abstention & injection (CP5, việc (b) của vai trò 4) |
| 4 | TODO | TODO | Stress Test & QA Lead | TODO |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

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
