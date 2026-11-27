# Bài tập cuối kỳ Introduction to Machine Learning

## Thành viên

- Mai Bảo Khang — 524H0016
- Phan Đình Phước — 524H0025
- Võ Tấn Tài — 524H0126

## Tổng quan và kết quả

Câu 1 triển khai backpropagation bằng NumPy và huấn luyện MLP phân loại chữ số MNIST bằng TensorFlow/Keras. Câu 2 phân loại sáu loại rác trong TrashNet bằng CNN và so sánh với SVM và Random Forest.

| Mô hình | Accuracy trên test | Macro F1 |
| --- | ---: | ---: |
| MNIST MLP với RMSprop | 97,61% | 0,9761 |
| TrashNet Basic CNN với augmentation | 66,93% | 0,6137 |
| TrashNet HOG SVM | 66,93% | 0,6704 |
| TrashNet HOG Random Forest | 67,19% | 0,6207 |

Audit đã nạp lại 41 model full và đối chiếu dự đoán trên các tập test đã giữ riêng. Bộ kiểm thử tự động đạt 23/23. [Kết quả chi tiết](EXPERIMENT_SUMMARY.md) · [Bằng chứng audit](results/final_audit.json) · [Log pytest](results/final_push_pytest.log)

## Cài đặt

Dùng Python 3.12 64-bit. Chạy các lệnh sau tại thư mục dự án trên Windows PowerShell.

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

Nếu Python Launcher chưa đăng ký Python 3.12, thay py -3.12 bằng đường dẫn đến python.exe của Python 3.12. Workspace đã kiểm thử có sẵn môi trường .venv312, chạy trực tiếp bằng .\.venv312\Scripts\python.exe.

Kho lưu các model full. Để tải các checkpoint CNN do Git LFS quản lý, cài Git LFS rồi chạy trong thư mục checkout.

    git lfs install
    git lfs pull

Model quick được tái tạo bằng python run_all.py --mode quick. Các archive dữ liệu được tải từ nguồn bên dưới. Có thể tái tạo toàn bộ model full bằng python run_all.py --mode full khi checkpoint chưa có.

Trên Linux hoặc WSL2, tạo virtual environment bằng các lệnh sau.

    python3.12 -m venv .venv-linux
    source .venv-linux/bin/activate
    python -m pip install -r requirements.txt

CPU là đủ để chạy tất cả thí nghiệm. Trên Linux hoặc WSL2 có NVIDIA driver phù hợp, cài thêm CUDA runtime của TensorFlow trong cùng virtual environment.

    python -m pip install 'tensorflow[and-cuda]==2.21.0'
    python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

TensorFlow tự dùng GPU khi nhận diện thiết bị. Bản TensorFlow đang dùng chạy CPU trên Windows native. Mỗi lần chạy ghi phiên bản thư viện, thông tin thiết bị, RAM, dung lượng trống và cấu hình vào thư mục kết quả. [Hướng dẫn cài đặt chính thức của TensorFlow](https://www.tensorflow.org/install/pip)

Nếu WSL2 thấy GPU qua nvidia-smi nhưng TensorFlow chỉ thấy CPU, thêm thư mục WSL driver và các thư viện CUDA cài trong virtual environment vào loader path của shell hiện tại. Workspace này đã xác minh GPU bằng các batch huấn luyện TrashNet trong .venv-gpu.

    if [ -n "$LD_LIBRARY_PATH" ]; then
        export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$LD_LIBRARY_PATH"
    else
        export LD_LIBRARY_PATH=/usr/lib/wsl/lib
    fi
    for lib in "$VIRTUAL_ENV"/lib/python3.12/site-packages/nvidia/*/lib; do
        if [ -d "$lib" ]; then export LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"; fi
    done
    python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

Các bảng benchmark trong workspace được chạy trên CPU AMD Ryzen 5 7235HS (4 core, 8 thread) với TensorFlow intra-op 4 thread. Một CNN fit đủ 12 epoch trên thiết bị này mất vài phút. Một smoke test riêng xác nhận huấn luyện trên RTX 3050 qua WSL2. [Log kiểm tra GPU](results/gpu_smoke.log)

## Dữ liệu

- **MNIST** của Yann LeCun, Corinna Cortes và Christopher J. C. Burges qua bản phân phối Keras. Archive có 60.000 ảnh development và 10.000 ảnh official test. Full mode chia development thành 54.000 train và 6.000 validation, phân tầng theo label. Pixel được chia cho 255 rồi đưa về 784 đặc trưng cho MLP. [MNIST trong Keras](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data)
- **TrashNet** của Gary Thung và Mindy Yang, *Classification of Trash for Recyclability Status*, Stanford CS229, 2016. Dự án dùng archive resized do tác giả công bố với sáu lớp cardboard, glass, metal, paper, plastic và trash. Kho gốc có giấy phép MIT. **Sinh viên cần xác nhận TrashNet chưa từng được dùng trong lớp.** [Kho TrashNet](https://github.com/garythung/trashnet) · [Bài viết gốc](https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf) · [Giấy phép kho gốc](https://github.com/garythung/trashnet/blob/master/LICENSE)

Tải trước dữ liệu bằng các lệnh dưới đây hoặc để chương trình tự tải khi chạy. Các archive được xác thực SHA-256.

    python -c "from Question_1_MLP.dataset import source; print(source())"
    python -m Question_2_CNN.download_dataset

Nếu kết nối từ Python bị chặn, lưu hai archive vào data/mnist.npz và data/trashnet.zip. Chương trình đọc TrashNet trực tiếp từ ZIP. [MNIST NPZ](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) · [TrashNet ZIP từ tác giả](https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip)

Hai dòng dưới đây lần lượt là SHA-256 của MNIST và TrashNet.

    731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1
    0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2

TrashNet được kiểm tra khả năng giải mã, SHA-256 file và SHA-256 của pixel RGB. Near-duplicate dùng dHash 64-bit kết hợp sai khác tuyệt đối trung bình trên thumbnail RGB 24×24. Các ảnh nối với nhau tạo thành một nhóm. Chương trình giữ một ảnh cho mỗi tập pixel trùng, cách ly nhóm chứa nhiều nhãn, và phân tầng theo nhãn ở cấp nhóm với mục tiêu 70% train, 15% validation, 15% test. Tỷ lệ số ảnh có thể lệch nhẹ vì kích thước nhóm. Các kiểm tra nhóm, pixel và file hash chạy trước huấn luyện. Phương pháp này có thể bỏ sót cùng một vật thể được chụp ở góc khác.

## Chạy thí nghiệm và kiểm thử

    python -m pytest tests -q
    python run_all.py --mode quick
    python run_all.py --mode full
    python predict.py --image path/to/image.jpg

Quick mode dùng ngân sách thấp và development holdout nội bộ. Full mode dùng toàn bộ dữ liệu được giữ lại, trừ thí nghiệm overfitting của MLP sử dụng tập train con 4.000 ảnh để bộc lộ khác biệt generalization trong cùng điều kiện. Có thể chạy riêng mỗi câu bằng tham số --question 1 hoặc --question 2. Để thử CLI với mô hình quick đã lưu, thêm --mode quick.

Trên Windows, dùng thư mục tạm trong workspace nếu thư mục tạm mặc định gặp lỗi quyền.

    python -m pytest tests -q --basetemp=D:\FINAL_ML\pytest_temp_local

Workspace có một ảnh TrashNet để thử CLI bằng python predict.py --image results/trashnet_demo.jpg. Log kiểm thử ghi cảnh báo deprecation từ Keras khi chuyển tensor sang mảng NumPy. [Log kiểm thử audit](results/audit_pytest.log)

Các đường dẫn được tính từ thư mục dự án. Cấu hình, seed, kiến trúc, hyperparameter và ngân sách epoch nằm trong [configs/experiments.json](configs/experiments.json). Chạy lại cùng lệnh sẽ tái sử dụng các run đã hoàn tất khi cấu hình, dữ liệu, phiên bản chính và checksum của artifact trùng nhau. Run bị gián đoạn sẽ chạy lại từ đầu. Nên chạy mỗi câu và mode trong một tiến trình tại một thời điểm. Thời gian chạy và kết quả số thực có thể thay đổi theo thiết bị và phiên bản thư viện.

## Phương pháp thí nghiệm

- **Câu 1** dùng MLP 784–128–64–10, ReLU và softmax, sparse categorical cross-entropy. Bốn optimizer dùng cùng dữ liệu, batch size, thứ tự shuffle, số epoch tối đa và initial weights theo từng seed. Learning rate được xác định trước cho từng optimizer. Không có bước tuning learning rate bằng test. Năm cấu hình regularization dùng optimizer thắng theo validation. L1/L2 áp dụng lên kernel các lớp ẩn. Checkpoint minimum validation objective dùng chung cho cả năm cấu hình. Early stopping thêm patience 4 và khôi phục best weights. Bảng ghi objective gồm penalty và data cross-entropy riêng để so sánh.
- **Câu 2** dùng 128×128 RGB và chia pixel cho 255 trong mô hình. Basic CNN dùng hai block convolution và Flatten. Deep CNN dùng ba block và GlobalAveragePooling. Regularized CNN thêm Batch Normalization và Dropout. Ba cấu hình dùng cùng ngân sách, split, Adam và checkpoint theo minimum validation cross-entropy. Full mode dùng hai seed CNN và ba seed MLP. CNN được xếp theo macro F1 trung bình trên validation, dùng cross-entropy để phá hòa. Quick và full dùng cùng quy tắc xếp hạng.
- **Baseline** dùng HOG trên ảnh grayscale 96×96 và histogram 16 bin mỗi kênh RGB, tổng cộng 1.812 đặc trưng. StandardScaler của SVM chỉ fit trên train. SVM thử hai giá trị C và Random Forest thử hai giá trị min_samples_leaf. Bảng lưu toàn bộ ứng viên cùng cờ selected. SVM dùng decision scores nội bộ để phân loại và không xuất confidence.
- **Cải tiến CNN** dùng cùng kiến trúc và initial weights theo từng seed. So sánh bản không augmentation, bản có augmentation huấn luyện, và bản có augmentation kết hợp ReduceLROnPlateau. Validation và test không augment. Các lịch sử ghi learning rate từng epoch, kể cả khi scheduler không kích hoạt.
- **Đánh giá** chọn cấu hình từ validation rồi ghi selection.json kèm checksum các checkpoint. Seed đại diện được định trước là seed đầu danh sách. Chỉ sau khi ghi lựa chọn, chương trình mở ảnh và nhãn cho giai đoạn đánh giá mô hình trên holdout. CNN, SVM và Random Forest được đánh giá trên cùng các ảnh TrashNet theo cùng thứ tự. Macro metrics lấy trung bình đều giữa các lớp. Weighted F1 lấy trung bình theo support. Generalization gap là train accuracy trừ validation accuracy tại checkpoint, với dropout và augmentation tắt.
- **Thời gian** training tính bằng giây cho model.fit, gồm validation và checkpoint thực thi trong quá trình fit. Baseline ghi thời gian fit và tách riêng thời gian trích xuất feature. Inference ghi milliseconds mỗi mẫu sau warm-up, trên input đã resize hoặc đã trích đặc trưng. Batch size thực tế được ghi trong test_metrics.json. Mỗi thời gian phản ánh giao thức và phần cứng tương ứng.

### Ghi chú kỹ thuật

Trong ví dụ NumPy, forward pass tính Z₁ = XW₁ + b₁, A₁ = tanh(Z₁), rồi dùng softmax trên logits A₁W₂ + b₂. Với softmax và cross-entropy trung bình, gradient logits bằng (P − Y) / N, trong đó Y là nhãn one-hot. Chain rule truyền gradient qua W₂ᵀ và đạo hàm tanh bằng 1 − A₁². Mỗi lớp lấy tích với transpose của đầu vào để tính gradient W và tổng theo batch để tính gradient b. [Rumelhart, Hinton và Williams, 1986](https://www.nature.com/articles/323533a0)

Gọi g là gradient trung bình trên batch và η là learning rate. GD, SGD và mini-batch SGD cùng cập nhật w ← w − ηg, với batch là toàn bộ dữ liệu, một mẫu, hoặc một nhóm mẫu tương ứng. Momentum tích lũy vận tốc v ← μv − ηg rồi cập nhật w ← w + v. RMSprop tích lũy trung bình trượt gradient bình phương s ← ρs + (1 − ρ)g² và dùng bước ηg / √(s + ε). Adam tích lũy moment m và s, hiệu chỉnh bias lần lượt bằng 1 − β₁ᵗ và 1 − β₂ᵗ, rồi dùng bước ηm̂ / (√ŝ + ε). [Keras Optimizers](https://keras.io/api/optimizers/) · [Kingma và Ba, Adam](https://arxiv.org/abs/1412.6980) · [Ví dụ số](results/question1/full/optimizer_update_examples.json)

Overfitting xuất hiện khi model học đặc trưng riêng của tập train và dự đoán kém hơn trên dữ liệu mới. L1 phạt tổng trị tuyệt đối của weight, khuyến khích weight bằng 0. L2 phạt tổng bình phương và hạn chế weight lớn. Dropout huấn luyện với các activation được tắt ngẫu nhiên. Early stopping dừng dựa trên validation loss và giữ best checkpoint. [Srivastava và cộng sự, 2014](https://jmlr.org/papers/v15/srivastava14a.html)

Các kernel CNN học dấu hiệu cục bộ như cạnh, hình dạng và kết cấu. Max pooling giảm độ nhạy với dịch chuyển nhỏ. Hai block của Basic CNN giữ đặc trưng ở nhiều vị trí trước khi Flatten, còn GlobalAveragePooling của Deep và Regularized CNN tổng hợp mỗi feature map với ít tham số hơn ở phần phân loại. Basic CNN dẫn đầu theo macro F1 trên validation trong ngân sách đã định. [LeCun và cộng sự, 1998](https://bottou.org/papers/lecun-98h) · [Bảng CNN](results/question2/full/cnn_comparison.csv)

## Mã nguồn và artifact

| Vị trí | Nội dung |
| --- | --- |
| Question_1_MLP/ | Dataset, NumPy backpropagation, optimizer update rules, MLP và thí nghiệm |
| Question_2_CNN/ | TrashNet audit, split, CNN, HOG baseline, đánh giá và dự đoán CLI |
| common/ | Runtime, checkpoint, truy vết run, các hàm metric và xuất biểu đồ |
| tests/ | Kiểm thử dataset, gradient, optimizer, mô hình, leakage, checkpoint và export |
| results/question1/{quick,full}/ | Bảng optimizer và regularization, learning curves, ví dụ NumPy, test report, ảnh dự đoán |
| results/question2/{quick,full}/ | Dataset audit, manifest, ba bảng validation, bảng test, biểu đồ và phân tích lỗi |
| models/{question1,question2}/{quick,full}/ | Checkpoint Keras và pipeline Joblib |

Các file histories/*.csv lưu metric theo epoch. Các file runs/*.json mô tả cấu hình của từng run và checksum artifact. Bảng comparison tổng hợp mean và sample standard deviation qua seed. Bảng hậu tố _runs giữ kết quả riêng từng seed. Standard deviation để trống khi chỉ có một run. Các PNG được xuất ở 240 DPI. File [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md) ghi các phát hiện đã có bằng chứng, và [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) đối chiếu yêu cầu với bằng chứng.
