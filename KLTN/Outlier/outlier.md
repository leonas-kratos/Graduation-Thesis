# Cấu trúc khóa luận

**Đề tài:** Nghiên cứu cải thiện định vị UWB trong nhà sử dụng mô hình học sâu trong môi trường LOS và NLOS
**Sinh viên thực hiện:** Đặng Minh Đức
**Tệp gốc:** `KLTN/main.tex` (XeLaTeX)

Tài liệu này mô tả cấu trúc của toàn bộ khóa luận: thứ tự các phần, nội dung từng mục, các hình vẽ, bảng biểu và công thức được sử dụng, cùng vị trí tệp nguồn tương ứng.

---

## 1. Sơ đồ tổng thể

```
PHẦN ĐẦU
├── Trang bìa                        title.tex
├── Trang bìa phụ (thông tin SV)     title_part2.tex
├── Lời cam đoan                     Declaration.tex        (số trang La Mã)
├── Lời cảm ơn                       Thanks.tex
├── Mục lục                          tableOfContent.tex
├── Danh mục từ viết tắt             abbreviations.tex
├── Danh mục hình vẽ và bảng biểu    listOfFiguresTables.tex
└── Tóm tắt                          Abstract.tex

PHẦN NỘI DUNG                        (số trang Ả-rập, bắt đầu từ 1)
├── Lời mở đầu                       Introduction.tex
├── Chương I                         (1.1 – 1.4)
├── Chương II                        (2.1 – 2.4)
├── Chương III                       (3.1 – 3.5)
├── Kết luận và hướng phát triển     Conclusion.tex
└── Tài liệu tham khảo               References.tex
```

Quy ước trình bày trong toàn bộ khóa luận:

- Hình vẽ, bảng biểu và công thức được đánh số theo chương (ví dụ Hình 1.2, Bảng 3.4, công thức (2.7)).
- Chữ viết hoa chỉ dùng cho tiêu đề chương, tiêu đề mục lớn và tên riêng; không viết hoa toàn bộ tên gọi kỹ thuật trong câu.
- Không chèn mã nguồn vào khóa luận; mọi công đoạn tính toán được diễn giải bằng văn bản, công thức và bảng.

---

## 2. Chương I — Tổng quan về định vị trong nhà bằng công nghệ UWB và bài toán phi tầm nhìn thẳng

**Vai trò:** đặt vấn đề, cung cấp cơ sở lý thuyết về công nghệ, về chuỗi CIR và về sai số phi tầm nhìn thẳng; khảo sát các phương pháp hiện có; xác định khoảng trống nghiên cứu.

| Mục | Tiêu đề | Nội dung chính | Hình/Bảng/Công thức |
|---|---|---|---|
| 1.1 | Tổng quan về công nghệ định vị trong nhà sử dụng băng siêu rộng | Khái niệm và đặc trưng tín hiệu UWB; lịch sử và chuẩn hóa; nguyên lý đo cự ly (ToA, ToF, TDoA, RSSI, AoA) và giao thức SS-TWR; ưu điểm và hạn chế | Bảng 1.1 (so sánh công nghệ định vị), công thức (1.1) |
| 1.2 | Đặc trưng kênh truyền CIR và hiện tượng phi tầm nhìn thẳng | Mô hình toán học của CIR; trạng thái LOS và NLOS; phân tích dạng sóng thực nghiệm của ba trạng thái; ảnh hưởng của sai số NLOS tới bài toán định vị và hai hướng xử lý | Hình 1.1, Hình 1.2, công thức (1.2) – (1.5) |
| 1.3 | Các phương pháp nhận dạng NLOS và thách thức triển khai trên thiết bị tài nguyên hạn chế | Bốn nhóm phương pháp: ngưỡng/thống kê, học máy truyền thống, học sâu, học sâu tối ưu cho nhúng; ba ràng buộc triển khai tại biên (băng thông và năng lượng, bộ nhớ, độ trễ) | Bảng 1.2 (so sánh định tính bốn nhóm phương pháp) |
| 1.4 | Kết luận chương I | Tổng kết bốn ý chính và dẫn sang Chương II | — |

**Kết luận cần đạt:** hai hướng xử lý sai số NLOS (loại bỏ liên kết hoặc bù trừ giá trị sai lệch) đều yêu cầu bước tiên quyết là nhận dạng trạng thái kênh truyền; khoảng trống nghiên cứu là mô hình vừa đủ chính xác để phân biệt nhiều loại vật cản, vừa đủ nhỏ để chạy trên vi điều khiển của nút UWB.

---

## 3. Chương II — Cơ sở lý thuyết và kiến trúc mô hình SPaG-Net đề xuất

**Vai trò:** trình bày phương pháp đề xuất, từ cơ sở lý thuyết tới kiến trúc mô hình và quy trình phát triển.

| Mục | Tiêu đề | Nội dung chính | Hình/Bảng/Công thức |
|---|---|---|---|
| 2.1 | Cơ sở lý thuyết của các kỹ thuật được sử dụng | Chuẩn hóa Z-score và phân tích thành phần chính; điều chuẩn thưa $L_1$ và bài toán Lasso; lượng hóa affine và suy luận số nguyên hoàn toàn 8-bit | Công thức (2.1) – (2.8) |
| 2.2 | Kiến trúc mô hình SPaG-Net và kỹ thuật gập lớp toán học | Cấu trúc ba khối của mô hình trong giai đoạn huấn luyện; chứng minh kỹ thuật gập lớp; mô hình sau khi gập và khả năng triển khai trên vi điều khiển | Bảng 2.1 (cấu trúc các tầng, tổng 12.793 tham số), công thức (2.9) – (2.16) |
| 2.3 | Quy trình phát triển và triển khai mô hình | Hai giai đoạn (ngoại tuyến trên máy tính và tại biên); danh mục 11 công đoạn kèm trạng thái thực hiện; phạm vi thực hiện của khóa luận | Bảng 2.2 (11 công đoạn) |
| 2.4 | Kết luận chương II | Tổng kết bốn ý chính và dẫn sang Chương III | — |

**Nội dung kỹ thuật cốt lõi cần nắm:**

- Mô hình khai thác cửa sổ 50 điểm mẫu quanh xung đầu tiên; phép chiếu PCA 50 chiều được đóng băng; vector cổng học được $\mathbf{g}$ với điều chuẩn $L_1$.
- Gập lớp toán học: $W_1^{\text{folded}} = P \cdot \operatorname{diag}(\mathbf{g}) \cdot W_1$. Đây là đẳng thức đại số tuyến tính, không gây sai lệch kết quả, không phát sinh thêm tham số ở mô hình triển khai.
- Mô hình sau khi gập có 10.243 tham số, tương đương một mạng truyền thẳng cùng cấu trúc tầng ẩn.
- Phạm vi thực hiện: tám công đoạn đầu đã hoàn thành; ba công đoạn cuối (nhúng vào phần sụn, đo trên vi điều khiển, tích hợp khối hiệu chỉnh sai số) là hướng phát triển tiếp theo.

---

## 4. Chương III — Hệ thống thực nghiệm và kết quả đánh giá

**Vai trò:** mô tả hệ thống đo đạc, quy trình xử lý dữ liệu và huấn luyện, trình bày toàn bộ kết quả định lượng và thảo luận.

| Mục | Tiêu đề | Nội dung chính | Hình/Bảng/Công thức |
|---|---|---|---|
| 3.1 | Hệ thống phần cứng và kịch bản thu thập dữ liệu thực nghiệm | Cấu hình module DWM1001 và tham số vô tuyến; ba kịch bản LOS, Board, Glass ở cự ly 3,15 m; định dạng dữ liệu ghi nhận và lưu ý về trường cự ly | Bảng 3.1 (cấu hình), Bảng 3.2 (kịch bản) |
| 3.2 | Tiền xử lý dữ liệu và phân chia tập dữ liệu | Trích cửa sổ 50 mẫu; chuẩn hóa Z-score chỉ ước lượng trên tập huấn luyện; chia 60/20/20 phân tầng, xáo trộn với khóa 456 | Bảng 3.3 (phân bố ba tập), công thức (3.1) |
| 3.3 | Huấn luyện mô hình, gập lớp và lượng hóa số nguyên | Cấu hình huấn luyện; kiểm chứng tính tương đương của phép gập; phân tích vector cổng; lượng hóa INT8 với 500 mẫu hiệu chuẩn | Bảng 3.4 (cấu hình huấn luyện) |
| 3.4 | Kết quả thực nghiệm và thảo luận | Kết quả phân loại và so sánh FP32 với INT8; phân tích ma trận nhầm lẫn; so sánh với CNN, MLP, LSTM; thảo luận về lượng hóa, về vai trò của khối PCA và cổng, về giới hạn của cơ chế thưa; các hạn chế của kết quả hiện tại | Bảng 3.5 (FP32 so với INT8), Bảng 3.6 (chỉ số theo nhãn), Bảng 3.7 (so sánh bốn kiến trúc), Hình 3.1 – 3.4, công thức (3.2) |
| 3.5 | Kết luận chương III | Tổng kết năm ý chính | — |

**Số liệu then chốt của khóa luận** (nguồn: `result/combined_3files/summary.txt`, `result/model_comparison/comparison_results.csv`):

| Chỉ số | Giá trị |
|---|---|
| Bộ dữ liệu | 30.000 mẫu CIR, ba nhãn cân bằng (10.000 mẫu mỗi nhãn) |
| Phân chia tập | 18.000 huấn luyện / 6.000 kiểm định / 6.000 kiểm tra |
| Độ chính xác FP32 (đã gập) | 95,68% |
| Độ chính xác INT8 | 95,70% |
| Chỉ số F1 vĩ mô INT8 | 95,69% |
| Độ chính xác theo nhãn (INT8) | LOS 96,25% — Board 99,10% — Glass 91,75% |
| Ma trận nhầm lẫn INT8 | [[1925, 5, 70], [9, 1982, 9], [144, 21, 1835]] |
| Kích thước mô hình | 40,54 KB (FP32) xuống 17,45 KB (INT8), nén 2,32 lần |
| Độ trễ (đo trên CPU máy tính) | 0,003 ms cho một mẫu |
| Số tham số sau khi gập | 10.243 |
| Sai lệch do gập lớp | 0,0000 điểm phần trăm |
| So sánh kiến trúc | SPaG-Net 95,95% / 12.793 tham số; CNN 95,85% / 58.435; MLP 95,52% / 10.243; LSTM 91,82% / 30.467 |

---

## 5. Phần kết luận và tài liệu tham khảo

- **Kết luận và hướng phát triển** (`Conclusion.tex`): năm kết quả chính; các hạn chế được nêu thẳng thắn; năm hướng phát triển, trong đó ưu tiên là triển khai trên vi điều khiển và xây dựng dữ liệu nhãn cho bài toán hiệu chỉnh sai số.
- **Tài liệu tham khảo** (`References.tex`): 13 tài liệu, đánh số theo thứ tự xuất hiện trong văn bản thông qua lệnh trích dẫn.

---

## 6. Những điểm cần lưu ý về tính chính xác của nội dung

Các nội dung sau đây đã được rà soát để bảo đảm mọi khẳng định trong khóa luận đều gắn với số liệu đã kiểm chứng:

1. **Chưa triển khai trên vi điều khiển.** Toàn bộ số liệu về kích thước và độ trễ được đo bằng trình thông dịch TensorFlow Lite trên máy tính. Các kết luận liên quan tới CMSIS-NN và thư viện nhúng được trình bày như định hướng triển khai, không phải kết quả đã đo.
2. **Cơ chế cổng chưa tạo thưa thực sự.** Với $\lambda = 10^{-2}$, cả 50 hướng đều được giữ lại, do đó mô hình triển khai có cùng số tham số với một mạng truyền thẳng thông thường. Vai trò thực tế của khối PCA và cổng được trình bày đúng theo kết quả quan sát.
3. **Độ chính xác của mô hình đề xuất tương đương mạng tích chập.** Chênh lệch 0,10 điểm phần trăm nằm trong phạm vi sai số thống kê với cỡ mẫu 6.000, nên khóa luận không kết luận mô hình đề xuất vượt trội về độ chính xác.
4. **Trường cự ly chưa dùng làm nhãn.** Nhãn của dữ liệu được xác lập theo kịch bản có kiểm soát; bài toán ước lượng sai số cự ly cần dữ liệu đo bổ sung với khoảng cách tham chiếu độc lập.
5. **Phạm vi dữ liệu còn hẹp.** Dữ liệu chỉ ở một cự ly và một cấu hình hình học, với ba trạng thái kênh truyền; kết quả phản ánh năng lực phân loại trong cùng môi trường đo.

---

## 7. Bản đồ tệp nguồn

| Thành phần | Đường dẫn |
|---|---|
| Tệp gốc | `main.tex` |
| Khai báo gói và macro | `source code/Preprocessor/premable.tex` |
| Trang bìa | `source code/Preprocessor/title.tex`, `title_part2.tex` |
| Mục lục, từ viết tắt, danh mục hình bảng | `source code/Preprocessor/tableOfContent.tex`, `abbreviations.tex`, `listOfFiguresTables.tex` |
| Phần đầu | `source code/PreChapter/Declaration.tex`, `Thanks.tex`, `Abstract.tex`, `Introduction.tex` |
| Chương I | `source code/Chapter/Chapter 1/1.1.tex` – `1.4.tex` |
| Chương II | `source code/Chapter/Chapter 2/2.1.tex` – `2.4.tex` |
| Chương III | `source code/Chapter/Chapter 3/3.1.tex` – `3.5.tex` |
| Kết luận, tài liệu tham khảo | `source code/Chapter/Conclusion.tex`, `References.tex` |
| Hình vẽ | `images/` |
| Kết quả thực nghiệm | `../result/` |
| Dữ liệu CIR | `../Data/` |
