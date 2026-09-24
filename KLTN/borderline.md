1. **Giải pháp Cổng PCA tự cắt tỉa linh hoạt:** Thay vì phải thử nghiệm thủ công số lượng thành phần chính $k$ cho từng môi trường khác nhau, cơ chế Cổng tự động gán trọng số tối ưu và triệt tiêu các hướng không quan trọng thông qua hàm phạt thưa $L_1$, nâng cao độ chính xác phân biệt trạng thái kênh truyền.
2. **Kỹ thuật Gập lớp toán học (Mathematical Folding):** Toàn bộ ma trận phép chiếu PCA $P \in \mathbb{R}^{50 \times 50}$ và vector cổng học được $\mathbf{g} \in \mathbb{R}^{50}$ được gập trực tiếp vào ma trận trọng số tầng Dense đầu tiên ($W_1^{\text{folded}} = P \cdot \operatorname{diag}(\mathbf{g}) \cdot W_1$). Mô hình suy luận thu gọn về dạng MLP tiêu chuẩn mà không phát sinh thêm bất kỳ chi phí tính toán hay bộ nhớ đệm trung gian nào ($\Delta_{\text{fold}} = 0.0000\text{ pp}$).
3. **Lợi ích thực tế của Lượng hóa Full-Integer INT8:** Khi triển khai trên vi điều khiển có tài nguyên hạn chế, Full-Integer INT8 nén mô hình từ 40.54 KB xuống chỉ còn 17.45 KB (nén 2.32×), giữ nguyên độ chính xác 95.70% (tăng nhẹ +0.02 pp so với FP32), độ trễ suy luận siêu nhanh 0.003 ms, cho phép thực thi trực tiếp trên nhân số nguyên của ARM Cortex-M mà không cần giả lập số thực.
4. **Ý nghĩa thiết kế hệ thống On-node/Edge AI:** Việc xử lý nhận dạng và phân loại kênh truyền (LOS, Board, Glass) ngay tại nút cảm biến UWB DWM1001 giúp đưa ra quyết định tức thì, loại bỏ hoàn toàn việc truyền chuỗi CIR thô gồm 1016 mẫu qua sóng vô tuyến về máy chủ. Điều này tiết kiệm đáng kể năng lượng pin, giảm nghẽn băng thông không dây và nâng cao tính bảo mật dữ liệu.

### 4.2. Hạn chế của nghiên cứu
1. **Phạm vi cự ly và môi trường đo đạc:** Dữ liệu thực nghiệm hiện tại được thu thập ở cự ly cố định 3.15 m trong phòng thí nghiệm. Cần mở rộng đo đạc ở nhiều cự ly khác nhau (từ 1 m đến trên 15 m) và trong nhiều môi trường thực tế (hành lang, nhà kho công nghiệp).
2. **Số lượng loại vật cản:** Hiện mới tập trung khảo sát 2 loại vật cản đại diện (tấm bảng gỗ và tấm kính). Cần bổ sung các vật cản phức tạp khác như kim loại, tường bê tông cốt thép và người di chuyển.
3. **Phạm vi bài toán đầu ra:** Mô hình hiện tại tập trung vào bài toán phân loại trạng thái kênh truyền (Classification); chưa mở rộng sang bài toán hồi quy ước lượng trực tiếp giá trị sai số khoảng cách (Ranging Error Regression).

---

## KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 1. Kết luận
Khóa luận đã nghiên cứu và xây dựng thành công mô hình học máy siêu nhẹ **SPaG-Net** phục vụ nhận dạng NLOS và phân loại vật cản UWB trên các thiết bị tài nguyên hạn chế. Các đóng góp chính gồm:
- Xây dựng hệ thống thực nghiệm trên phần cứng DecaWave DWM1001 (chip DW1000 + MCU nRF52832 ARM Cortex-M4), giao thức SS-TWR và thu thập bộ dữ liệu gồm **30.000 mẫu CIR thực tế** (10.000 mẫu LOS, 10.000 mẫu Board, 10.000 mẫu Glass).
- Thiết kế cơ chế Cổng tự cắt tỉa $L_1$ trên không gian PCA cố định, khai thác hiệu quả cửa sổ 50 mẫu CIR quanh First Path ($FP\_IDX - 2 .. FP\_IDX + 47$).
- Đề xuất và chứng minh kỹ thuật gập lớp toán học đưa mô hình về dạng MLP thuần túy không phát sinh chi phí tính toán khi suy luận ($\Delta_{\text{fold}} = 0.0000\text{ pp}$).
- Lượng hóa thành công mô hình sang chuẩn Full-Integer INT8 với dung lượng chỉ **17.45 KB** (nén 2.32× so với FP32), độ trễ suy luận **0.003 ms**, và đạt độ chính xác **95.70\%** trên 6.000 mẫu kiểm thử (Board đạt 99.10\%, LOS đạt 96.25\%, Glass đạt 91.75\%, Macro-F1 đạt 95.69\%).
- Đánh giá đối sánh chứng minh SPaG-Net đạt độ chính xác cao nhất (95.95\%) và Macro-F1 cao nhất (95.94\%), vượt trội hơn CNN (95.85\%), MLP (95.52\%) và LSTM (91.82\%); đặc biệt nhận dạng trạng thái LOS đạt 96.60\% (vượt CNN 93.75\%), kích thước nhỏ hơn CNN 4.5× và loại bỏ hoàn toàn độ trễ 165 ms của LSTM.

### 2. Hướng phát triển
- Mở rộng tập dữ liệu thực nghiệm ở nhiều khoảng cách cự ly và môi trường đa dạng.
- Khảo sát thêm các chủng loại vật cản mới (kim loại, tường bê tông, người di chuyển).
- Mở rộng kiến trúc SPaG-Net cho bài toán **Hồi quy ước lượng sai số khoảng cách (Ranging Error Regression)** để trực tiếp bù trừ khoảng cách đo.
- Triển khai và đo đạc mức tiêu thụ năng lượng thực tế trên các dòng phần cứng chip UWB thế hệ mới (DecaWave DW3000 series tuân theo IEEE 802.15.4z).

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
