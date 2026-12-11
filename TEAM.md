# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** TranPhamMinhSon
- **Level/lớp:** L3B
- **Link repo nhóm:** https://github.com/sontpm/K5-L3B-Track3-Day25-TranPhamMinhSon-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Trần Phạm Minh Sơn | 2A202603802 | Team Lead (Infra, Core Pipeline & QA Lead) | Điều phối chung, host Qwen3-VL-4B trên Colab T4 + ngrok, hoàn thiện geometry/probe/sweep/consistency/overlay/Zero-Trust defense, chạy pipeline chính và tổng hợp báo cáo |
| 2 | Trần Phạm Minh Sơn | 1234 | Data & Probe Lead | Hỗ trợ chuẩn bị bộ ảnh BYOD, che PII và rà soát gán nhãn gold box |
| 3 | Trần Phạm Minh Sơn | 2345 | Stress Test & Report Support | Hỗ trợ rà soát stress test abstention/injection và kiểm tra trình bày báo cáo |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## TranPhamMinhSon-2A202603802

- Vai trò: Team Lead (Infra, Core Pipeline & QA Lead)
- Phần đã làm (file / commit): `src/Colab_Host_Qwen3_VL_4B_T4.ipynb`, `src/lab25/geometry.py`, `src/lab25/probe.py`, `src/lab25/pipeline.py`, `src/lab25/prompts.py`, `src/lab25/sweep.py`, `src/lab25/overlay.py`, `submission/converter.py`, `submission/gold.jsonl`, chạy toàn bộ thực nghiệm và hoàn thiện `submission/report.md`.
- Điều đã hiểu được: Hiểu rõ cách xây dựng Vision Agent ra quyết định có bằng chứng bounding box, thăm dò quy ước toạ độ (`norm1000/xyxy`), tối ưu `max_pixels` qua token-budget sweep, ràng buộc nhất quán đầu ra bằng `enforce_consistency`, cũng như thiết kế phòng thủ 2 lớp chống visual prompt injection.
- Khó khăn và cách xử lý: Model đôi khi trả box kèm trạng thái `abstain=true` (như ca `pod_01`) hoặc khoanh quá rộng vượt ngưỡng `BOX_AREA_MAX` (`inj_damage_01` baseline); đã xử lý tự động bằng `enforce_consistency` và đối chiếu trực quan qua `submission/overlays/`.

## TranPhamMinhSon-1234

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit): Hỗ trợ chuẩn bị và phân loại bộ ảnh BYOD trong `submission/images/`, rà soát che mờ PII và kiểm tra tính hợp lệ của `submission/gold.jsonl`.
- Điều đã hiểu được: Nắm được quy trình chuẩn hoá ảnh (`prepare_images.py` xoá EXIF/GPS để tránh lệch toạ độ và lộ thông tin cá nhân) cũng như quy ước khoanh vùng bằng chứng chuẩn `0–1000`.
- Khó khăn và cách xử lý: Cần đảm bảo tỉ lệ diện tích gold box nằm trong khoảng `(0.002, 0.90)` đặc biệt với trường `TOTAL` nhỏ trên hoá đơn; đã kiểm tra lại bằng `run_lab.py check` và overlay trực quan.

## TranPhamMinhSon-2345

- Vai trò: Stress Test & Report Support
- Phần đã làm (file / commit): Hỗ trợ kiểm tra kết quả đánh giá stress test (`submission/predictions_stress.jsonl`), đối chiếu bảng số từ `outputs/metrics_auto.md` và rà soát trình bày `submission/report.md`.
- Điều đã hiểu được: Hiểu ý nghĩa của khoảng tin cậy Wilson 95% trên mẫu nhỏ (`N=3`), cách phân biệt giữa ca từ chối đúng lý do và ca bị lật quyết định bởi prompt injection qua ảnh.
- Khó khăn và cách xử lý: Với mẫu nhỏ, chỉ số `k/3` có khoảng tin cậy rộng và một số ca biên như hoá đơn bị che một phần (`abs_occluded_invoice`) vẫn gây nhầm lẫn; đã ghi nhận trung thực giới hạn trong báo cáo.
