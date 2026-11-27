# Bằng chứng thực nghiệm đã xác minh

## Backpropagation

Finite differences và gradient giải tích khớp ở cả W1, b1, W2 và b2, với sai số tuyệt đối lớn nhất 1,65 × 10⁻¹¹. MLP NumPy giảm cross-entropy trên bảng chân trị XOR từ 0,730055 xuống 0,003832 sau 600 bước và khớp cả bốn đầu ra. Đây là ví dụ tính toán dùng cho phần lý thuyết. [Gradient check](results/question1/full/gradient_check_results.json) · [Forward và backward](results/question1/full/backpropagation_example.json)

## Câu 1 full · MNIST

RMSprop đạt validation accuracy trung bình cao nhất qua ba seed ở checkpoint minimum validation loss. Các chênh lệch giữa optimizer trong thiết lập này dưới 0,23 điểm phần trăm. Các learning rate được ấn định trước cho từng optimizer. [Bảng optimizer](results/question1/full/optimizer_comparison.csv) · [Learning curves](results/question1/full/learning_curves.png)

| Optimizer | Validation accuracy trung bình ± SD | Thời gian fit trung bình (s) | Best epoch trung bình |
| --- | ---: | ---: | ---: |
| SGD | 97,683% ± 0,073 điểm % | 17,24 | 14,67 |
| SGD với Momentum | 97,789% ± 0,164 điểm % | 18,13 | 6,33 |
| RMSprop | 97,906% ± 0,139 điểm % | 21,42 | 8,00 |
| Adam | 97,817% ± 0,104 điểm % | 19,55 | 7,33 |

Trong thí nghiệm overfitting trên 4.000 ảnh train, dropout tăng validation accuracy 0,789 điểm phần trăm và giảm gap từ 5,906 xuống 5,292 điểm phần trăm. L2 tăng validation accuracy 0,594 điểm phần trăm và gap tăng lên 6,269 điểm phần trăm. L1 có gap thấp nhất, 4,633 điểm phần trăm, đồng thời làm validation accuracy giảm 0,561 điểm phần trăm. Early stopping giảm số epoch fit trung bình từ 30 xuống 18 và khôi phục cùng checkpoint như baseline theo dữ liệu validation. [Bảng regularization](results/question1/full/regularization_comparison.csv) · [Learning curves regularization](results/question1/full/regularization_learning_curves.png)

| Cấu hình regularization | Validation accuracy | Generalization gap (điểm %) | Validation data cross-entropy |
| --- | ---: | ---: | ---: |
| Baseline | 93,028% | 5,906 | 0,2503 |
| L1 | 92,467% | 4,633 | 0,2595 |
| L2 | 93,622% | 6,269 | 0,2365 |
| Dropout | 93,817% | 5,292 | 0,2290 |
| Early stopping | 93,028% | 5,906 | 0,2503 |

Trên 10.000 ảnh official test, MLP chính với RMSprop đạt accuracy 97,61% và macro F1 0,9761. MLP dropout của thí nghiệm 4.000 ảnh đạt accuracy 93,90% và macro F1 0,9381. Hai model dùng quy mô train khác nhau. Kết luận về dropout dựa trên so sánh cùng tập train trong bảng regularization. [Lựa chọn theo validation](results/question1/full/selection.json) · [Test RMSprop](results/question1/full/test_metrics.json) · [Test dropout](results/question1/full/regularization_final/test_metrics.json)

MLP chính dự đoán sai 239 ảnh official test. Hai lỗi có hướng thường gặp nhất là 7 thành 2 (18 ảnh) và 9 thành 7 (13 ảnh). [Confusion matrix](results/question1/full/confusion_matrix.csv) · [Ảnh dự đoán sai](results/question1/full/incorrect_examples.png)

## Kiểm tra dữ liệu TrashNet

Archive cung cấp 2.527 ảnh giải mã được và không phát hiện file ảnh hỏng. Kiểm tra phát hiện 3 cặp ảnh có cùng pixel với nhãn xung đột và 56 cặp near-duplicate theo ngưỡng cấu hình. Sáu ảnh thuộc các nhóm xung đột được cách ly. Không có nhóm, hash pixel hoặc hash file nào lặp giữa các partition được dùng trong quick mode. [Nguồn và thống kê audit](results/question2/quick/dataset_source.json) · [Các cặp ảnh](results/question2/quick/duplicate_pairs.csv) · [Manifest quick](results/question2/quick/dataset_split_manifest.csv)

Full mode giữ lại 2.521 ảnh với 1.761 train, 376 validation và 384 test. HOG SVM chọn C = 10, đạt validation accuracy 68,35% và macro F1 0,6385. Random Forest chọn min_samples_leaf = 1, đạt validation accuracy 68,09% và macro F1 0,5927. Cả hai fit trên cùng tập train và chọn hyperparameter bằng validation macro F1. [Manifest full](results/question2/full/dataset_split_manifest.csv) · [Bảng baseline](results/question2/full/traditional_ml_comparison.csv)

## Câu 2 full · So sánh kiến trúc CNN

Basic CNN dẫn đầu về validation macro F1 và accuracy trung bình qua hai seed. Ba kiến trúc có cùng kích thước ảnh, tập train và validation, batch size, optimizer và ngân sách 12 epoch. Validation chọn Basic CNN cho thí nghiệm augmentation và scheduling. [Bảng CNN](results/question2/full/cnn_comparison.csv) · [Learning curves](results/question2/full/learning_curves.png)

| Kiến trúc | Validation accuracy | Validation macro F1 trung bình ± SD | Thời gian fit trung bình (s) |
| --- | ---: | ---: | ---: |
| Basic CNN | 60,24% | 0,5420 ± 0,0300 | 151,20 |
| Deep CNN | 58,64% | 0,5005 ± 0,0302 | 169,96 |
| Regularized CNN | 56,65% | 0,5019 ± 0,0075 | 255,90 |

## Câu 2 full · Cải tiến và test cuối

Augmentation tăng validation accuracy 7,31 điểm phần trăm, tăng macro F1 0,0969 và giảm generalization gap 11,00 điểm phần trăm so với Basic CNN. Kết hợp ReduceLROnPlateau tăng validation macro F1 0,0615 so với Basic CNN. Kết quả macro F1 của phương án kết hợp thấp hơn phương án augmentation 0,0354. Learning rate thực sự giảm trong cả hai seed của phương án kết hợp. Validation chọn augmentation. [Bảng cải tiến](results/question2/full/improvement_comparison.csv) · [Chênh lệch theo metric](results/question2/full/improvement_deltas.csv) · [Lịch sử seed 17](results/question2/full/histories/augmentation_schedule_seed17.csv) · [Lịch sử seed 31](results/question2/full/histories/augmentation_schedule_seed31.csv)

| Biến thể Basic CNN | Validation accuracy | Macro precision | Macro recall | Macro F1 | Val loss | Gap (điểm %) | Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 60,24% | 0,5734 | 0,5496 | 0,5420 | 1,1083 | 14,52 | 151,20 |
| Augmentation | 67,55% | 0,6928 | 0,6273 | 0,6389 | 0,9329 | 3,51 | 164,38 |
| Augmentation và scheduling | 64,63% | 0,6272 | 0,5994 | 0,6035 | 0,9453 | 4,37 | 168,28 |

Bảy cấu hình đã được cố định trước đánh giá trên cùng 384 ảnh test. Basic CNN với augmentation và HOG SVM có cùng accuracy 66,93%. HOG SVM đạt macro F1 cao nhất trong bộ so sánh và Random Forest có accuracy cao nhất. Mô hình CNN dùng cho CLI là cấu hình đã chọn theo validation. [Quyết định được lưu](results/question2/full/selection.json) · [Bảng test](results/question2/full/final_model_comparison.csv) · [Biểu đồ test](results/question2/full/model_comparison.png)

| Model đã cố định | Test accuracy | Test macro F1 | Test weighted F1 |
| --- | ---: | ---: | ---: |
| Basic CNN | 55,99% | 0,5365 | 0,5468 |
| Deep CNN | 54,43% | 0,4612 | 0,5206 |
| Regularized CNN | 54,95% | 0,5019 | 0,5466 |
| Basic CNN với augmentation | 66,93% | 0,6137 | 0,6551 |
| Basic CNN với augmentation và scheduling | 64,84% | 0,6218 | 0,6442 |
| HOG SVM | 66,93% | 0,6704 | 0,6662 |
| HOG Random Forest | 67,19% | 0,6207 | 0,6614 |

CNN đã chọn dự đoán sai 127 ảnh test. Hai lỗi thường gặp nhất là metal thành glass (19 ảnh) và plastic thành paper (18 ảnh). Lớp trash có recall 20% trên 20 ảnh test. Tập train có 419 ảnh paper và 96 ảnh trash. Kết quả thể hiện khó khăn của lớp trash trong split này. Ảnh của cùng vật thể ở góc khác có thể vượt qua bộ lọc near-duplicate. Khả năng tổng quát trên rác hỗn hợp hoặc ảnh ngoài môi trường thu thập vẫn chưa được đo. [Phân tích lỗi](results/question2/full/error_analysis.md) · [Ảnh dự đoán sai](results/question2/full/misclassified_examples.png) · [Báo cáo theo lớp](results/question2/full/classification_report.csv)

## Quick mode

Hai pipeline chạy từ download cache đến lưu checkpoint, biểu đồ và đánh giá trên development holdout. MLP chọn SGD với Momentum và đạt accuracy 88,50% trên 600 ảnh development holdout. Basic CNN đạt accuracy 28,84% và macro F1 0,1376 trên 267 ảnh development holdout. Các số này chỉ mô tả smoke run với ngân sách thấp. [Quick MNIST](results/question1/quick/test_metrics.json) · [Quick TrashNet](results/question2/quick/test_metrics.json)

## Audit cuối

- Đã nạp và chấm lại 41 model full từ checkpoint với dữ liệu gốc. Metric dự đoán trên train, validation và 9 lần đánh giá test khớp artifact. Đã tính lại thứ hạng theo validation và đối chiếu checksum của các model đã chọn. Sáu mô phỏng optimizer khớp cả hai bước cập nhật. [Audit checkpoint và optimizer](results/final_audit.json)
- Đã đọc 83 CSV và tái tạo khớp pixel của 4 learning curve, 9 confusion matrix và bộ ảnh lỗi TrashNet. Ba artifact XOR được tái tạo và khớp. [Audit CSV](results/audit_csvs.json) · [Audit hình](results/audit_plots.json)
- Đã tái tạo split từ archive có checksum khớp. MNIST không có ảnh trùng pixel chính xác giữa train, validation và official test. TrashNet không có giao giữa các split theo path, file hash, pixel hash hoặc nhóm near-duplicate đã nhận diện. Thống kê của SVM scaler khớp với feature train. Khả năng cùng vật thể xuất hiện ở góc chụp khác vẫn là giới hạn của heuristic. [Manifest MNIST](results/question1/full/dataset_split_manifest.csv) · [Manifest TrashNet](results/question2/full/dataset_split_manifest.csv)
- Pytest đạt 23/23 với basetemp trong workspace. Xác nhận TrashNet chưa từng dùng trong lớp vẫn chờ sinh viên. [Log kiểm thử](results/audit_pytest.log) · [Trạng thái yêu cầu](IMPLEMENTATION_STATUS.md)
