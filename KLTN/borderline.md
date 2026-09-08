1. **Giải pháp Cổng $L_1$ tự cắt tỉa linh hoạt:** Thay vì phải thử nghiệm thủ công số lượng thành phần chính $k$ cho từng môi trường khác nhau, cơ chế Cổng tự động triệt tiêu các hướng không quan trọng, cho phép triển khai cùng một quy trình huấn luyện trên nhiều công trường/môi trường IoT khác nhau.
2. **Lợi ích thực tế của Lượng hóa Full-Integer INT8:** Khi triển khai trên vi điều khiển không có bộ hỗ trợ tính toán số thực FPU phần cứng, Full-integer INT8 đảm bảo toàn bộ luồng xử lý chạy trên nhân CMSIS-NN số nguyên, tránh hoàn toàn việc bị tụt hiệu năng do phải giả lập số thực bằng phần mềm.
3. **Ý nghĩa thiết kế hệ thống On-node/Edge AI:** Việc xử lý nhận dạng NLOS ngay tại Nút UWB (Anchor/Tag) giúp đưa ra quyết định định vị theo thời gian thực (trễ 0.56 ms), loại bỏ hoàn toàn việc truyền chuỗi CIR thô qua sóng vô tuyến về máy chủ. Điều này tiết kiệm đáng kể năng lượng pin, giảm nghẽn băng thông không dây và nâng cao tính bảo mật dữ liệu.

### 4.2. Hạn chế của nghiên cứu
1. **Suy giảm độ chính xác trên tập Bregar:** Khi lượng hóa INT8 trên tập dữ liệu Bregar, độ chính xác giảm từ 92.18% xuống 89.55%. Nguyên nhân do Bregar tổng hợp dữ liệu từ 6 kênh UWB khác nhau, tạo ra biên giới phân loại phức tạp hơn.
2. **Kỹ thuật Lượng hóa:** Nghiên cứu hiện áp dụng Lượng hóa sau huấn luyện (PTQ). Chưa thử nghiệm kỹ thuật Huấn luyện nhận biết lượng hóa (Quantization-Aware Training - QAT).
3. **Phạm vi đầu ra:** Mô hình mới dừng lại ở bài toán phân loại nhị phân (LOS/NLOS), chưa mở rộng sang ước lượng trực tiếp giá trị sai số khoảng cách (Ranging Error Regression).

---

## KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 1. Kết luận
Khóa luận đã nghiên cứu và xây dựng thành công mô hình học máy nhẹ **SPaG-Net** phục vụ nhận dạng NLOS UWB trên các thiết bị tài nguyên hạn chế. Các đóng góp chính gồm:
- Thiết kế cơ chế Cổng tự cắt tỉa $L_1$ trên không gian PCA cố định, giúp loại bỏ việc tìm kiếm thủ công số lượng thành phần.
- Đề xuất giải pháp gập lớp tuyến tính gập hoàn toàn toán học PCA và Cổng vào lớp Dense đầu tiên, đưa mô hình về dạng MLP thuần túy không phát sinh thêm chi phí tính toán khi suy luận.
- Lượng hóa thành công mô hình sang chuẩn Full-Integer INT8 và triển khai trên vi điều khiển STM32F401RE.
- Đạt độ chính xác **93.76%** ở dạng INT8 với dung lượng trọng số chỉ **10.45 KB**, RAM **3.6 KB** và thời gian thực thi cực nhanh **0.56 ms**, vượt qua các mô hình SOTA hiện nay như LightMamba, TinySA, OCT.

### 2. Hướng phát triển
- Nghiên cứu áp dụng kỹ thuật **Huấn luyện nhận biết lượng hóa (QAT)** để nâng cao độ chính xác trên các tập dữ liệu đa kênh phức tạp như Bregar.
- Mở rộng kiến trúc SPaG-Net cho bài toán **Hồi quy ước lượng sai số khoảng cách (Ranging Error Regression)** để trực tiếp bù trừ khoảng cách đo.
- Tích hợp và đo đạc mức độ tiêu thụ năng lượng thực tế (Power Consumption/Energy per Inference) trên các dòng phần cứng chip UWB thế hệ mới (DW3000 series).

---

## TÀI LIỆU THAM KHẢO

1. A. F. Molisch et al., "A comprehensive standardized model for ultrawideband propagation channels," *IEEE Trans. Antennas Propag.*, vol. 54, no. 11, pp. 3151–3166, Nov. 2006.
2. S. Maranò, W. M. Gifford, H. Wymeersch, and M. Z. Win, "NLOS identification and mitigation for localization based on UWB experimental data," *IEEE J. Sel. Areas Commun.*, vol. 28, no. 7, pp. 1026–1035, Sep. 2010.
3. K. Bregar and M. Mohorčič, "Improving indoor localization using convolutional neural networks on computationally restricted devices," *IEEE Access*, vol. 6, pp. 17429–17441, 2018.
4. T. Wang, Y. Shu, L. Qiao, D. Ding, and G. Li, "LightMamba: A resource-efficient deep-learning method for UWB NLOS identification based on selective state-space modeling," *IEEE Internet Things J.*, vol. 13, no. 5, pp. 8735–8748, Mar. 2026.
5. Y. Wu, X. He, L. Mo, and Q. Wang, "Self-attention-assisted TinyML with effective representation for UWB NLOS identification," *IEEE Internet Things J.*, vol. 11, no. 15, pp. 25471–25479, Aug. 2024.
6. Y. Jiang, H. Liu, Z. Yang, J. Wu, and W. Dong, "Optimizing UWB CIR truncation for NLOS identification on MCU deployment," *IEEE Commun. Lett.*, vol. 30, pp. 1091–1095, 2026.
7. B. Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference," in *Proc. IEEE/CVF CVPR*, 2018, pp. 2704–2713.
8. L. Lai, N. Suda, and V. Chandra, "CMSIS-NN: Efficient neural network kernels for Arm Cortex-M CPUs," *arXiv preprint arXiv:1801.06601*, 2018.
9. DW1000 Application Note APS006 Part 3: DW1000 Metrics for Estimation of Non Line Of Sight Operating Conditions, DecaWave Ltd., Dublin, Ireland, 2016.
10. R. Tibshirani, "Regression shrinkage and selection via the Lasso," *J. R. Stat. Soc. B*, vol. 58, no. 1, pp. 267–288, 1996.
