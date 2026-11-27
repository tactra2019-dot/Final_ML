# Theo dõi yêu cầu bài tập cuối kỳ

Đối chiếu với đề bài gốc Final exam - Machine Learning.docx và yêu cầu triển khai chi tiết. PASS xác nhận bằng chứng hiện có. PENDING đánh dấu công việc hoặc xác nhận còn chờ. Quick và full có dữ liệu đầu ra riêng. Hai câu dùng các test set chính thức của giao thức full sau bước lưu quyết định validation.

| Yêu cầu | Mã nguồn | Kiểm tra hoặc artifact | Trạng thái |
| --- | --- | --- | --- |
| Câu 1 · Giải thích forward, chain rule, backward và cập nhật weight/bias | README.md, Question_1_MLP/backprop_numpy.py | Ba artifact XOR được tái tạo và khớp, gradient check đạt | PASS |
| Câu 1 · Nguyên lý và cập nhật của GD, SGD, mini-batch SGD, momentum, RMSprop và Adam | README.md, Question_1_MLP/optimizer_math.py | Kiểm tra lại 12 bước số trong optimizer_update_examples.json, gồm bias correction của Adam | PASS |
| Câu 1 · MNIST, chuẩn hóa, split, stats và ảnh mẫu | Question_1_MLP/dataset.py | Tái tạo split 54.000/6.000/10.000. Không có pixel trùng chính xác giữa các split | PASS |
| Câu 1 · MLP 784–128–64–10, sparse cross-entropy và code huấn luyện minh họa | Question_1_MLP/models.py, experiments.py | 27 checkpoint full được nạp và chấm lại | PASS |
| Câu 1 · So sánh bốn optimizer theo seed và initial weights chung | Question_1_MLP/experiments.py | optimizer_comparison.csv, learning_curves.png, histories/, runs/ | PASS quick và full |
| Câu 1 · Giải thích overfitting, so sánh baseline, L1, L2, dropout và early stopping | README.md, Question_1_MLP/experiments.py | regularization_comparison.csv, regularization_learning_curves.png, EXPERIMENT_SUMMARY.md | PASS quick và full |
| Câu 1 · Freeze và official test, metrics, confusion matrix, ví dụ và model | Question_1_MLP/run_question1.py | selection.json, test_metrics.json, classification_report.csv, correct_examples.png, incorrect_examples.png | PASS official test |
| Câu 2 · Bài toán sáu lớp, nguồn, giấy phép và checksum | Question_2_CNN/download_dataset.py | dataset_source.json và archive thật | PASS |
| Câu 2 · Dataset chưa được dùng trong lớp | README.md | Xác nhận từ sinh viên | PENDING |
| Câu 2 · Corrupt, exact/near-duplicate, nhãn xung đột và phân tầng theo nhóm | Question_2_CNN/preprocessing.py | corrupted_images.csv, duplicate_pairs.csv, dataset_split_manifest.csv, tests/test_data.py | PASS quick và full |
| Câu 2 · RGB resize, normalization, split stats, ảnh mẫu và augmentation | Question_2_CNN/preprocessing.py, cnn_models.py | dataset_statistics.csv, class_distribution.png, dataset_samples.png, preprocessing_examples.png | PASS quick và full |
| Câu 2 · Mô tả kiến trúc chọn và sự phù hợp với phân loại rác | README.md, Question_2_CNN/cnn_models.py | Đặc trưng ảnh cục bộ, pooling và kết quả validation | PASS |
| Câu 2 · Basic, Deep và Regularized CNN, ngân sách và checkpoint chung | Question_2_CNN/cnn_models.py, experiments.py | cnn_comparison.csv, cnn_comparison.png, learning_curves.png | PASS quick và full validation |
| Câu 2 · HOG SVM và Random Forest cùng split, train-only scaler và Joblib | Question_2_CNN/traditional_ml.py | traditional_ml_comparison.csv, tests/test_training.py, models/question2/ | PASS quick và full validation |
| Câu 2 · So sánh thêm augmentation và learning-rate scheduling | Question_2_CNN/experiments.py | improvement_comparison.csv, improvement_deltas.csv, improvement_learning_curves.png | PASS quick và full |
| Câu 2 · Freeze và suite đánh giá cuối cùng, metrics và thời gian | Question_2_CNN/evaluation.py | selection.json, final_model_comparison.csv, model_comparison.png, evaluation/ | PASS 7 cấu hình trên full test |
| Câu 2 · Phân tích nhầm lớp, imbalance và ảnh dự đoán sai | Question_2_CNN/evaluation.py | error_analysis.md, misclassified_predictions.csv, misclassified_examples.png, confusion_matrix.png | PASS quick và full |
| Câu 2 · CLI dự đoán, confidence, xác suất và top-3 | predict.py, Question_2_CNN/predict.py | tests/test_training.py, results/quick_prediction.json, results/full_prediction.json | PASS quick và full |
| Hai câu · Cấu hình, environment, checkpoint, resume, CSV/JSON/PNG | configs/experiments.json, common/, run_all.py | environment.json, configuration.json, histories/, runs/, results/full_resume.log | PASS quick và full, tái sử dụng 41 full run |
| Hai câu · Kiểm thử tự động, chạy quick và full | tests/, run_all.py | audit_pytest.log, quick.log, full_question1.log, full_question2.log | PASS 23 tests với basetemp trong workspace |
| Hướng dẫn tái lập, trích dẫn dataset và tài liệu kỹ thuật | README.md, EXPERIMENT_SUMMARY.md | Nguồn gốc đã đối chiếu, SHA-256 khớp, dependency và prediction CLI đã kiểm tra | PASS |
| Báo cáo học thuật và slide | Giai đoạn sau | Bảng kết quả và ví dụ đã sẵn sàng | PENDING theo yêu cầu |

Audit cuối đã đối chiếu SHA-256 của 41 model và lịch sử, chấm lại từ checkpoint, đọc 83 CSV và tái tạo khớp pixel của 4 learning curve, 9 confusion matrix và bộ ảnh dự đoán sai TrashNet. Cả bảy model TrashNet dùng cùng 384 ID test theo đúng thứ tự. Không phát hiện trùng split theo ID, hash pixel, hash file hoặc nhóm near-duplicate đã nhận diện. SVM scaler khớp mean và variance của feature train. [Audit checkpoint](results/final_audit.json) · [Audit CSV](results/audit_csvs.json) · [Audit hình](results/audit_plots.json) · [Log pytest](results/audit_pytest.log)
