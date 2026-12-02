# Checklist Final — Nhóm 10 · MLHAT

**Nộp một file `10.pptx` tại Moodle → Project → Final Poster trước 23:59, thứ Bảy 05/12/2026 (giờ Việt Nam), theo ảnh Moodle.** File gồm đúng **một slide A2 dọc (42 × 59,4 cm)**, trình bày cả phân tích lý thuyết của milestone 3 và thí nghiệm kiểm chứng của lab. Nhóm sẽ dùng chính poster để trình bày và trả lời câu hỏi tại buổi thi vấn đáp. [Project Overview](https://hcmus-cs-ta.github.io/lab-book/intro-ml/project/statement/) · [Empirical Demonstration](https://hcmus-cs-ta.github.io/lab-book/intro-ml/project/statement/empirics/)

## 1. Viết phần phân tích lý thuyết

Yêu cầu tối thiểu của milestone 3. [Critical Analysis](https://hcmus-cs-ta.github.io/lab-book/intro-ml/project/statement/analysis/)

- [x] Viết 3 điểm mạnh, mỗi điểm có cơ chế và bằng chứng.
- [x] Viết lập luận lý thuyết cho 2 hạn chế và đối chiếu từng dự đoán với kết quả Final.
- [x] Chốt hai hướng nghiên cứu cho poster. Mỗi hướng nằm ngay dưới hạn chế tương ứng và là đề xuất cho nghiên cứu sau Final.

### Ba điểm mạnh của MLHAT

1. **Một phép chia có thể giúp dự đoán nhiều nhãn cùng lúc.** MLHAT chấm mỗi phép chia bằng mức giảm tổng entropy nhị phân của các nhãn. Ví dụ, nếu một nút nhận hai tổ hợp `00` và `11` với tần suất bằng nhau, mỗi nhãn có entropy 1 bit. Một đặc trưng tách đúng hai tổ hợp làm tổng entropy giảm từ 2 bit xuống 0. Ví dụ minh họa trực tiếp lợi ích của một nhánh chung khi hai nhãn cùng phụ thuộc vào một đặc trưng. Công thức dùng xác suất biên của từng nhãn nên phạm vi lập luận dừng ở lợi ích đó. [Paper §3.4, Eq. (8), (10)–(12)](https://arxiv.org/html/2410.20242v1#S3.SS4)
2. **Mỗi lá có thể chọn bộ dự đoán phù hợp với lượng dữ liệu tại chỗ.** Một lá mới có thể dùng kNN trên các tổ hợp nhãn đã gặp. Một lá đã nhận nhiều mẫu nhưng vẫn khó chia có thể dùng tổ hợp các mô hình hồi quy logistic học theo từng nhãn. Nhờ vậy hai vùng của cùng một cây có thể dùng hai cách dự đoán khác nhau tại cùng một thời điểm. Trong khảo sát của tác giả trên 8 bộ dữ liệu, ngưỡng lượng mẫu tại lá đứng thứ hai về mức ảnh hưởng đến kết quả tối ưu theo subset accuracy. Đây là bằng chứng từ khảo sát tham số của paper. [Paper §3.3](https://arxiv.org/html/2410.20242v1#S3.SS3) · [§4.2, Hình 3 và Bảng 5](https://arxiv.org/html/2410.20242v1#S4.SS2)
3. **Cây có thể thử một nhánh mới trước khi thay nhánh đang dùng.** Khi lỗi tăng tại một nút, MLHAT huấn luyện cây nền tại nút đó. Nếu cây nền kém hơn đủ rõ, cây chính được giữ lại. Ở pilot của nhóm trên SynHPGrad, lần so đầu cho chênh lệch lỗi *nền trừ chính* là 0,06066, dưới cận 0,08513 nên hai cây tiếp tục học. Đến mẫu 25.719, chênh lệch vượt cận và cây nền bị bỏ. Chuỗi sự kiện này cho thấy một cảnh báo vẫn cho phép giữ nhánh chính sau khi thử phương án thay thế. [Paper §3.5, Eq. (16)](https://arxiv.org/html/2410.20242v1#S3.SS5) · [Log và cận tại hai thời điểm](#kết-quả-pilot-seed-1)

### Hai hạn chế lý thuyết và kết quả kiểm chứng

#### 1. Ngưỡng trọng số cố định khiến nhánh ít nhận mẫu phải chờ lâu

**Lập luận.** Trong bản tái triển khai, cây nền chỉ được so lỗi khi trọng số tích lũy vượt `kappa_alt`. Gọi $p$ là tỷ lệ mẫu của toàn stream đi tới nút đang xét. Nếu tỷ lệ này ổn định và mỗi mẫu tới nút đóng góp trung bình một đơn vị trọng số, thì sau $t$ mẫu toàn stream, trọng số kỳ vọng của cây nền xấp xỉ $pt$. Thời gian tích lũy đủ trọng số vì vậy có quy mô $\kappa_{alt}/p$ mẫu. Một nút chỉ nhận 10% lưu lượng có thể phải chờ khoảng mười lần lâu hơn nút gốc cho cùng ngưỡng. Nếu trạng thái mới của dữ liệu kết thúc trước lúc đủ ngưỡng, cây có thể bỏ lỡ cơ hội xét thay nhánh trong giai đoạn đó. [Paper §3.5–3.6](https://arxiv.org/html/2410.20242v1#S3.SS5) · [Điều kiện so lỗi của nhóm](../src/mlhat/drift.py)

**Kiểm chứng bằng FINAL-01.** Dự đoán ở nút gốc là tăng ngưỡng sẽ kéo dài thời gian từ khi mở cây nền đến lần so lỗi đầu tiên. Trên SynHPGrad, ba mức **100 / 200 / 500** cho thời gian chờ lần lượt **96,3 ± 2,3 / 201,0 ± 19,7 / 503,7 ± 12,3 mẫu** (trung bình ± SD qua ba seed). Cả 9 cây nền ở gốc đều bị bỏ. Batch xác nhận độ trễ tới *lần so đầu tiên* ở gốc. Hệ quả đối với nút ít nhận mẫu vẫn là dự đoán lý thuyết. [Biểu đồ FINAL-01](figures/final01-threshold.png) · [9 run theo ngưỡng và seed](#run-wb-theo-seed)

##### Hướng 1 — Điều chỉnh ngưỡng so lỗi theo lưu lượng của nhánh

Ước lượng tỷ lệ mẫu đi tới từng nút từ dữ liệu trước khi mở cây nền. Đặt ngưỡng so lỗi bằng 200 nhân với tỷ lệ đó, kèm một ngưỡng sàn để nhánh thưa vẫn tích lũy đủ quan sát. Giữ ngưỡng tham gia dự đoán ở 200 và dùng cùng cận sai số ở Eq. (16) để quyết định thay hoặc bỏ cây. Cách này cho phép kiểm tra riêng tác dụng của việc **bắt đầu so lỗi sớm hơn**.

Thử trên các stream có drift cục bộ ở nhánh nhận 10%, 50% hoặc 100% số mẫu. Với cùng stream và seed, đối chiếu với ngưỡng cố định 200. Đo số mẫu toàn stream từ lúc mở cây nền tới lần so đầu, Example F1 tại nhánh sau drift và số lần thay nhánh trên luồng đối chứng ổn định. Hướng này đáng theo đuổi nếu nhánh thưa được xét sớm hơn mà vẫn giữ được F1 và không tăng số lần thay nhánh trên đối chứng.

#### 2. Hamming loss làm yếu tín hiệu drift chỉ tác động một nhãn

**Lập luận.** ADWIN trong cấu hình của paper theo dõi Hamming loss, tức tỷ lệ nhãn dự đoán sai trên mỗi mẫu. Với $L$ nhãn có trọng số bằng nhau, nếu xác suất sai của một nhãn tăng $\Delta$ còn các nhãn khác giữ nguyên, kỳ vọng Hamming loss chỉ tăng $\Delta/L$. Vì ADWIN so trung bình lỗi giữa hai đoạn của cửa sổ, một thay đổi lớn ở nhãn quan trọng vẫn có thể tạo chênh lệch nhỏ ở tín hiệu nó quan sát. Ta dự đoán cảnh báo có thể đến muộn hơn khi theo dõi lỗi trung bình. Công thức xác định độ suy giảm tín hiệu, còn độ trễ cụ thể phụ thuộc chuỗi lỗi. [Paper §3.5](https://arxiv.org/html/2410.20242v1#S3.SS5) · [Lựa chọn metric, Bảng 5](https://arxiv.org/html/2410.20242v1#S4.SS2)

**Kiểm chứng bằng FINAL-02.** Trên cùng dự đoán cố định của SynHPSud, nhóm đảo riêng `class0` từ mẫu 8.001. Trong 1.000 mẫu sau mốc, lỗi nhãn tăng **0,480** so với đối chứng và Hamming loss tăng **0,060**, đúng bằng **0,480/8**. ADWIN dùng Hamming báo chậm hơn ADWIN theo `class0` **160 ± 32 mẫu** qua ba seed. Cả hai đều phát hiện ở cả ba lần đảo nhãn. Bộ theo dõi riêng được biết trước nhãn bị đảo, nên phép thử đo cái giá của việc lấy trung bình khi vị trí drift đã biết. [Biểu đồ FINAL-02](figures/final02-label-drift.png) · [3 run theo seed](#run-wb-theo-seed)

##### Hướng 2 — Phát hiện drift theo từng nhãn khi chưa biết nhãn nào đổi

Chạy một ADWIN trên chuỗi lỗi đúng/sai của mỗi nhãn. Khi một bộ phát hiện báo lỗi tăng, ghi thời điểm và nhãn phát cảnh báo. Càng nhiều nhãn thì càng có nhiều cơ hội báo nhầm. Hiệu chỉnh độ nhạy trên các stream ổn định riêng để cả hệ thống có cùng mức báo giả trên 10.000 mẫu với ADWIN dùng Hamming loss, rồi cố định cấu hình trước khi đánh giá.

Mở rộng FINAL-02 bằng cách lần lượt đảo từng nhãn trong tám nhãn, giữ cùng dự đoán và seed giữa hai phương pháp. Chỉ trình đánh giá biết nhãn được đảo. Đo độ trễ, tỷ lệ bỏ sót, tỷ lệ cảnh báo đầu tiên chỉ đúng nhãn và số báo giả trên stream đối chứng mới. Tiêu chí thành công là phát hiện sớm hơn ở cùng mức báo giả, đồng thời chỉ ra được nhãn bị ảnh hưởng.

## 2. Thiết kế và chạy lab kiểm chứng

- [x] Triển khai, chạy pilot và hoàn tất **12 run local** theo config Final. Tổng hợp kết quả và vẽ hình từ JSON.
- [x] Tải hai stream từ Hugging Face bằng code, kiểm revision và checksum theo manifest. Giữ thứ tự stream và quy trình **dự đoán → tính metric → học** ở các đoạn có huấn luyện online. FINAL-02 đảo một cột nhãn trong bộ nhớ khi tạo đối chứng.
- [x] Upload cả 12 run Final vào **project công khai `mlhat-team10-exp2`** với tag `final-empirics` và mã thí nghiệm. Kiểm tra config, seed, metric và biểu đồ qua API không cần đăng nhập. [Project W&B](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2)
- [x] Ghi ánh xạ **thí nghiệm → script/config → link W&B từng run → kết quả** trong README. [Bảng run Final trong README](../README.md#final--run-wb-theo-seed)
- [x] Đưa script, config, hình và hướng dẫn tái lập Final lên nhánh review `final-empirics` của repo GitHub nhóm. [Quy tắc triển khai và tái lập](https://hcmus-cs-ta.github.io/lab-book/intro-ml/project/statement/reproduction/)

### Phạm vi chạy

Repo có **6 run EXP-01 trên Yeast** và **18 run EXP-02 trên SynHPSud/SynHPGrad**. Slide 27–29 của deck Midterm và báo cáo EXP-02 ghi sáu run MLHAT bật drift đều mở rồi bỏ cây nền ở root, với **0 lần thay cây** ở cấu hình đã chạy. Ablation bật/tắt drift này là bằng chứng nền để đặt câu hỏi Final. Báo cáo cũng ghi các lựa chọn triển khai ADWIN và cách kết hợp dự đoán cần được tính đến khi diễn giải. [README](../README.md) · [Kết quả EXP-02](exp2-results.md) · [Quyết định nhóm](decisions.md)

Chạy **FINAL-01** để đo quyết định sau khi cây nền đã mở, và **FINAL-02** để đo tín hiệu dùng để phát hiện drift. Batch chính có **9 run mô hình + 3 run phân tích ADWIN**, tất cả dùng seed mô hình `1, 2, 3` và dữ liệu tải qua manifest đã ghim. Cả hai thí nghiệm dùng chung runner. [Runner Final](../experiments/run_final.py) · [Config Midterm](../configs/exp2_hyperplane.json) · [Manifest Hugging Face](../data/manifests/hyperplane-hf.json)

### FINAL-01 — Độ nhạy với ngưỡng dùng cây nền

**Câu hỏi.** Với drift dần, ngưỡng `kappa_alt` ảnh hưởng bao nhiêu đến thời điểm cây nền đủ điều kiện tham gia dự đoán hoặc được xét thay cây chính? Trên SynHPGrad ở Midterm, cả ba seed với ngưỡng 200 đều mở cây nền tại mẫu 25.152 rồi bỏ cây. Cây đủ trọng số mới qua được ngưỡng và chênh lệch lỗi vẫn phải vượt cận ở Eq. (16) để xảy ra promote. [Kết quả EXP-02](exp2-results.md) · [Paper §3.5–3.6](https://arxiv.org/html/2410.20242v1) · [Code quyết định drift](../src/mlhat/drift.py)

| Mục | Cấu hình chốt |
| --- | --- |
| Dữ liệu | `SynHPGrad`, đủ **50.000 mẫu**, thứ tự gốc, 30 đặc trưng và 8 nhãn. Tâm drift theo tài liệu ở mẫu 12.500, 25.000, 37.500. Phân tích chính quanh tâm 25.000 vì cả ba seed Midterm có sự kiện ở đó. |
| Mô hình và đối chứng | Chỉ chạy `MLHAT` bật drift. **100 / 200 / 500**, với **200** làm mức đối chứng theo cấu hình Midterm. Chạy cả ba mức bằng runner Final để có cùng cách ghi log và đặt seed. |
| Config | Ba config dùng chung `configs/exp2_hyperplane.json` làm gốc. Runner chỉ thay `mlhat.kappa_alt` giữa ba mức. Cả ba cùng bật `seed_knn=true`, giữ `delta_alt=0.05`, `adwin_delta=0.002`, `eta=750`, `lambda=1` và các thiết lập mô hình còn lại. [Mức 100](../configs/final01_kappa100.json) · [Mức 200](../configs/final01_kappa200.json) · [Mức 500](../configs/final01_kappa500.json) |
| Batch | **3 mức × 3 seed = 9 run**. Chạy mỗi config một lần với mặc định cả ba seed. Tên JSON chứa mã thí nghiệm, mức ngưỡng và seed. |

Lệnh mẫu cho mức 200 dưới đây chạy cả ba seed. Đổi tên config để chạy hai mức còn lại. [Runner Final](../experiments/run_final.py)

```powershell
python -u -m experiments.run_final --config configs/final01_kappa200.json
```

- **Đo chính.** Ở root, ghép sự kiện theo ID node và vòng đời cây nền. Log mẫu mở, mẫu đầu tiên trong vòng đời có `W_alt > kappa_alt`, mẫu thay hoặc bỏ, và `W_alt`, hai ước lượng lỗi cùng cận `epsilon_alt` lúc so sánh. Báo số mẫu từ lần mở đến lần đủ ngưỡng và đến quyết định đối với cây nền đang tồn tại hoặc mở trong khoảng **25.001–27.000**. Ghi thời điểm thực nếu sự kiện đã xảy ra trước cửa sổ, và ghi trạng thái chưa mở, chưa đủ ngưỡng hoặc chưa thay/bỏ nếu cần đến hết mẫu 27.000.
- **Đo chất lượng.** Tính Example F1 trong khoảng **25.001–27.000**, bằng trung bình hai điểm rolling 1.000 mẫu tại 26.000 và 27.000. Báo mean ± SD qua ba seed và chênh lệch theo cặp so với mức 200. F1 toàn stream là số phụ.
- **Đọc kết quả.** Nếu mức 500 vào ngưỡng muộn hơn nhưng các mức đều bỏ cây, kết luận về thời gian chờ và lý do loại theo log. Chỉ ghi nhận cải thiện chất lượng khi F1 có bằng chứng đi kèm. Quét này thay cùng một ngưỡng dùng trong cả so lỗi và kết hợp dự đoán. Mở rộng sau Final bằng cách thử ngưỡng riêng cho hai mục đích hoặc ngưỡng theo lượng mẫu đến node. [Code định tuyến và dùng cây nền](../src/mlhat/tree.py)

### FINAL-02 — Độ nhạy của Hamming loss với drift một nhãn

**Câu hỏi.** Khi chỉ lỗi của một trong tám nhãn đổi, ADWIN dùng Hamming loss có báo chậm hơn hoặc bỏ sót so với ADWIN xem lỗi nhãn đó không? Trên cùng mẫu và cùng dự đoán, nếu chỉ nhãn mục tiêu thay đổi thì chênh lệch Hamming loss giữa hai điều kiện đúng bằng chênh lệch lỗi nhãn mục tiêu chia 8. Thí nghiệm đo hệ quả của tín hiệu này lên cảnh báo. [Paper §3.5, §4.2 và §4.5](https://arxiv.org/html/2410.20242v1)

| Mục | Cấu hình chốt |
| --- | --- |
| Dữ liệu | Tải `SynHPSud` từ manifest rồi dùng **12.000 dòng đầu**, giữ thứ tự. Mốc drift gốc đầu tiên theo protocol là 12.500. Giữ nguyên đặc trưng và cả 8 nhãn của bản đối chứng. |
| Mô hình tạo dự đoán | Dùng phần `mlhat` của config EXP-02 với **`drift_enabled=false`** và `seed_knn=true`. Học trên mẫu **1–4.000** theo test-then-train. Đóng băng mô hình và lấy một chuỗi dự đoán cho mẫu **4.001–12.000** mỗi seed. |
| Nhiễu có kiểm soát | Ngay trong script, tạo cặp điều kiện **giữ nguyên nhãn** và **đảo `class0` thành `1 - class0` từ mẫu 8.001**. Bảy nhãn còn lại và toàn bộ dự đoán giống nhau giữa hai điều kiện. Hai điều kiện dùng chung chuỗi dự đoán để cô lập tín hiệu của detector. |
| Detector | Mỗi seed có **4 lượt ADWIN độc lập**: hai điều kiện nhãn × hai tín hiệu **Hamming loss 8 nhãn** và **lỗi 0/1 của `class0`**. Dùng River `0.26.1`, `delta=0.002`, giữ các thiết lập ADWIN còn lại như mặc định. Nạp lịch sử từ 4.001 và ghi cảnh báo khi `drift_detected` và ước lượng lỗi tăng, bám điều kiện mở cây nền của nhóm. |
| Config và batch | Chạy `python -u -m experiments.run_final --config configs/final02_label_drift.json`. **3 run W&B, mỗi seed một run** chứa cả bốn lượt ADWIN để đối chiếu theo cặp. [Config FINAL-02](../configs/final02_label_drift.json) |

- **Đo chính.** Trong khoảng **8.001–12.000**, báo cảnh báo đầu tiên, độ trễ `mẫu cảnh báo - 8001` và số seed bỏ sót nếu hết cửa sổ chưa báo trong điều kiện đảo nhãn. Với điều kiện giữ nguyên, báo số cảnh báo trong cùng cửa sổ để đối chiếu báo giả. Hiển thị từng seed và tổng số bỏ sót trên 3 seed.
- **Đo tín hiệu.** Báo trung bình lỗi `class0` và Hamming loss trong khoảng 7.001–8.000 và 8.001–9.000 ở cả hai điều kiện. Kiểm tra chênh lệch giữa hai điều kiện trong cùng cửa sổ sau mốc đúng tỷ lệ `1/8`. Vẽ tín hiệu theo thời gian và đánh dấu mốc 8.001 cùng các cảnh báo.
- **Đọc kết quả.** Nếu thay đổi lỗi dương rõ nhưng Hamming báo chậm hoặc bỏ sót trong khi đối chứng theo nhãn báo được, đó là bằng chứng cho hạn chế ở cấu hình này. Nếu hai detector báo tương tự, báo mức pha loãng đo được và giới hạn kết luận về độ trễ. Detector theo `class0` biết trước nhãn mục tiêu. Phép thử đo cảnh báo trên dự đoán cố định. Hướng tiếp theo là theo dõi nhãn tự động và kiểm soát báo giả khi số nhãn tăng.

### Phân công A/B/C

| Thành viên | FINAL-01 | FINAL-02 |
| --- | --- | --- |
| **A — Phạm Thái Minh** | Rà log trọng số, lỗi và cận ở root theo Eq. (16). Viết phần giải thích cơ chế cho poster. | Kiểm tra lập luận `Δ/8` và xác nhận dữ liệu giữa hai điều kiện chỉ khác `class0` sau mốc 8.001. |
| **B — Vòng Bảo Thắng** | Kiểm tra cách tính F1 đã chốt, đối chiếu config/seed giữa các run và kiểm tra link W&B. | **Chủ trì.** Rà runner và chạy batch FINAL-02. Tổng hợp metric, làm hình và ghép poster. |
| **C — Đàng Trung Hiện** | **Chủ trì.** Chạy 9 run, rà vòng đời từng cây nền và làm hình thời điểm mở/đủ ngưỡng/thay/bỏ. | Review quy tắc cảnh báo ADWIN, cách tính độ trễ và bỏ sót. Cùng B rà diễn giải trước khi đưa lên poster. |

Batch này dùng `python -m experiments.upload_final` để đưa JSON đã đo lên project W&B. Uploader dùng ID cố định theo SHA-256 của JSON, đính kèm bảng và hình, rồi ghi URL sau khi xác minh công khai. [Uploader](../experiments/upload_final.py) · [Vai trò nhóm](team-roles.md)

### Kết quả pilot seed 1

Pilot chạy local với Python 3.13.5, River 0.26.1, NumPy 2.3.4, SciPy 1.16.3 và scikit-learn 1.7.2 trên Windows. Runner xác minh SHA-256 theo manifest. Bản chạy có thay đổi local so với HEAD `76fdd019` và chưa upload lên W&B. Dùng thư mục đầu ra mới khi tái chạy vì runner giữ nguyên JSON đã có.

Kiểm tra ban đầu với cách đặt seed Midterm cho thấy cây nền bị bỏ ở mẫu 25.819, so với 25.815 trong EXP-02. River `KNNClassifier` mặc định tạo SWINN với `seed=None`. Config Final bật `seed_knn=true` để ghim SWINN theo seed từng lá. Đối chiếu giữa ba mức dùng cùng config Final và cùng cách đặt seed. Các phép đo Midterm vẫn dùng cấu hình gốc. [Seed của bộ dự đoán tại lá](../src/mlhat/leaves.py) · [Kết quả EXP-02](exp2-results.md)

```powershell
python -u -m experiments.run_final --config configs/final01_kappa200.json --seed 1 --output-dir artifacts/final-pilot-seeded
python -u -m experiments.run_final --config configs/final02_label_drift.json --seed 1 --output-dir artifacts/final-pilot-seeded
```

**FINAL-01.** SynHPGrad, đủ **50.000 mẫu**, `kappa_alt=200`. Root mở một cây nền và bỏ cây đó, với **0 lần thay cây**.

| Mốc tại root | Mẫu | Số mẫu kể từ lúc mở | Trọng số cây nền |
| --- | ---: | ---: | ---: |
| Mở cây nền | 25.152 | 0 | 0 |
| So lỗi lần đầu khi vượt ngưỡng | 25.356 | 204 | 201 |
| Bỏ cây nền | 25.719 | 567 | 556 |

Lúc so lần đầu, chênh lệch lỗi cây nền trừ cây chính là **0,06066176**, dưới cận **0,08513001**, nên giữ cả hai. Lúc bỏ cây nền, chênh lệch là **0,05180776**, vượt cận **0,05180553**. Example F1 là **0,263381** trong cửa sổ 25.001–27.000 và **0,121539** trên toàn stream. Pilot chỉ đo mức 200. JSON pilot lưu local tại `artifacts/final-pilot-seeded/FINAL-01_kappa200_seed1.json`.

**FINAL-02.** Mốc đảo `class0` tại mẫu **8.001**. Hai detector đều phát hiện khi đảo nhãn và **0 cảnh báo** trên đối chứng giữ nguyên đến mẫu 12.000.

| Điều kiện | Tín hiệu ADWIN | Lỗi TB 7.001–8.000 | Lỗi TB 8.001–9.000 | Cảnh báo đầu tiên từ 8.001 | Trễ (mẫu) |
| --- | --- | ---: | ---: | ---: | ---: |
| Giữ nguyên | Hamming loss | 0,281000 | 0,279875 | Không có | — |
| Giữ nguyên | Lỗi `class0` | 0,307000 | 0,260000 | Không có | — |
| Đảo `class0` | Hamming loss | 0,281000 | 0,339875 | 8.224 | 223 |
| Đảo `class0` | Lỗi `class0` | 0,307000 | 0,740000 | 8.064 | 63 |

So trên cùng 1.000 mẫu sau mốc, điều kiện đảo nhãn làm lỗi `class0` tăng **0,480** và Hamming loss tăng **0,060**, đúng tỷ lệ **1/8**. Hamming báo chậm hơn **160 mẫu** trong seed 1. Đối chứng theo nhãn đã biết nhãn bị tác động. JSON pilot lưu local tại `artifacts/final-pilot-seeded/FINAL-02_seed1.json`.

Thời gian đo, chưa tính tải và kiểm tra dữ liệu, là **331,2 giây** cho FINAL-01 và **26,1 giây** cho FINAL-02. Bộ kiểm thử qua **42 test**, gồm kiểm tra seed SWINN, cửa sổ sự kiện cây nền và phép đối chứng một nhãn.

### Kết quả batch chính

Đã hoàn tất và upload **12/12 run**, gồm 9 run FINAL-01 và 3 run FINAL-02. Hai run lặp lại cấu hình pilot khớp toàn bộ metric, đường biểu diễn và log sự kiện với pilot sau khi ghim SWINN. Các độ lệch chuẩn dưới đây là **SD mẫu** qua ba seed. Batch chạy trên Windows, Python 3.13.5 và River 0.26.1, từ bản làm việc local tại HEAD `76fdd019`. Artifact W&B của mỗi run có `batch_summary.json` chứa bảng tổng hợp và SHA-256 của 12 JSON phép đo. [Bảng link theo seed](#run-wb-theo-seed)

```powershell
python -m pip install -e ".[online,data,plots]"
foreach ($kappa in 100, 200, 500) {
    python -u -m experiments.run_final --config "configs/final01_kappa$kappa.json" --output-dir artifacts/final-batch
}
python -u -m experiments.run_final --config configs/final02_label_drift.json --output-dir artifacts/final-batch
python -m experiments.report_final --input-dir artifacts/final-batch --output-dir artifacts/final-report
```

Các lệnh chạy lại cần thư mục đầu ra mới nếu JSON đã tồn tại. Runner tổng hợp xác minh từng tổ hợp config, seed và SHA-256 dataset trước khi vẽ. [Runner tổng hợp](../experiments/report_final.py)

#### Run W&B theo seed

Cả 12 run ở trạng thái `Finished` và có tag `final-empirics`. Mỗi run có config, metric, biểu đồ và artifact chứa JSON gốc. [Project W&B](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2)

| Thí nghiệm | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| FINAL-01 · `kappa_alt=100` | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/finalc3e2e4310b755c3d) | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/final3c4b2d20246278a7) | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/final338daf84e38bcf9a) |
| FINAL-01 · `kappa_alt=200` | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/finalff18aeaf5cddc2cf) | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/finald9e761b4d7d5e6ca) | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/finala11efbe8644b226b) |
| FINAL-01 · `kappa_alt=500` | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/finaldffdb532c77b555c) | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/final08eff831161f4071) | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/final35ed0e139fc7f111) |
| FINAL-02 · SynHPSud | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/final99708ae0363e349b) | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/finalbcc7eb1e81e2131a) | [run](https://forge.coreweave.com/wandb/ml-group10-24khmt1-2026/mlhat-team10-exp2/runs/final548856af6c097eb8) |

#### FINAL-01 — Ngưỡng cao hơn làm chậm lần so lỗi đầu tiên

| `kappa_alt` | Từ mở tới so lỗi đầu tiên (mẫu) | Từ mở tới bỏ cây (mẫu) | F1 mẫu 25.001–27.000 | ΔF1 ghép seed so với 200 | F1 toàn stream |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 96,3 ± 2,3 | 445,7 ± 136,4 | 0,261342 ± 0,008978 | +0,006418 ± 0,001676 | 0,121987 ± 0,000228 |
| 200 | 201,0 ± 19,7 | 445,7 ± 136,4 | 0,254924 ± 0,008922 | 0 (đối chứng) | 0,121730 ± 0,000223 |
| 500 | 503,7 ± 12,3 | 602,0 ± 116,5 | 0,248790 ± 0,000944 | −0,006133 ± 0,009451 | 0,121485 ± 0,000601 |

Cả **9/9 run** mở đúng một cây nền ở root quanh tâm drift giữa, đều tại mẫu **25.152**. Cả chín cây nền bị bỏ trong cửa sổ, với **0 lần thay cây ở root** trên toàn stream. Ngưỡng 100 và 200 có cùng thời điểm bỏ cây theo từng seed, dù lần so lỗi đầu tiên ở mức 100 đến sớm hơn. Ở mức 500, seed 3 bỏ cây ngay tại lần so đầu tiên, mẫu 25.659.

| `kappa_alt` | Seed | Mẫu so lỗi đầu tiên | Mẫu bỏ cây | F1 mẫu 25.001–27.000 | ΔF1 so với 200 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 1 | 25.247 | 25.719 | 0,268600 | +0,005219 |
| 100 | 2 | 25.247 | 25.450 | 0,251302 | +0,005702 |
| 100 | 3 | 25.251 | 25.624 | 0,264124 | +0,008333 |
| 200 | 1 | 25.356 | 25.719 | 0,263381 | 0 |
| 200 | 2 | 25.332 | 25.450 | 0,245600 | 0 |
| 200 | 3 | 25.371 | 25.624 | 0,255790 | 0 |
| 500 | 1 | 25.666 | 25.719 | 0,248852 | −0,014529 |
| 500 | 2 | 25.642 | 25.884 | 0,249702 | +0,004102 |
| 500 | 3 | 25.659 | 25.659 | 0,247817 | −0,007974 |

Mức 100 có F1 trong cửa sổ cao hơn mức 200 ở cả ba seed. Mức 500 thấp hơn ở hai seed. Chênh lệch trung bình giữa ba mức trên toàn stream nhỏ hơn **0,0006 F1**. Kết quả áp dụng cho một stream, ba seed và cách triển khai dùng chung ngưỡng cho dự đoán kết hợp và xét thay cây.

![Vòng đời cây nền và Example F1 theo ngưỡng trên SynHPGrad](figures/final01-threshold.png)

Vạch dọc đánh dấu tâm drift tại mẫu 25.000. Các đường xám ở đồ thị F1 nối cùng seed giữa các ngưỡng. [PNG FINAL-01](figures/final01-threshold.png)

#### FINAL-02 — Tín hiệu yếu hơn và cảnh báo chậm hơn khi drift chỉ ở một nhãn

| Seed | Mẫu cảnh báo với lỗi `class0` | Mẫu cảnh báo với Hamming loss | Trễ `class0` | Trễ Hamming | Hamming chậm hơn |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.064 | 8.224 | 63 | 223 | 160 |
| 2 | 8.064 | 8.256 | 63 | 255 | 192 |
| 3 | 8.064 | 8.192 | 63 | 191 | 128 |
| **Mean ± SD** | — | — | **63 ± 0** | **223 ± 32** | **160 ± 32** |

Trên các mẫu **8.001–9.000**, phép đảo nhãn làm lỗi `class0` tăng **0,480** và Hamming loss tăng **0,060** so với đối chứng cùng dự đoán, đúng tỷ lệ **1/8** ở cả ba seed. Cả hai detector có **0/3 seed bỏ sót** khi đảo nhãn và **0 cảnh báo** trên ba lượt đối chứng giữ nguyên nhãn. Kết quả đo độ nhạy của ADWIN với cùng chuỗi dự đoán cố định. Đối chứng theo nhãn biết trước `class0` là nhãn bị tác động.

![Độ trễ ADWIN và tín hiệu lỗi theo thời gian cho ba seed](figures/final02-label-drift.png)

Hình dùng trung bình theo khối 250 mẫu và dải ± SD mẫu qua ba seed. Vạch dọc nét chấm là mốc đảo nhãn. Vạch nhỏ màu cam là mẫu cảnh báo đầu tiên của từng seed. Hai biểu đồ tín hiệu dùng thang trục dọc riêng để thấy độ biến động của từng metric. [PNG FINAL-02](figures/final02-label-drift.png)

## 3. Ghép poster và nộp

- [ ] Tạo **một slide A2 dọc**. Trình bày ngắn bối cảnh và các điểm mạnh, rồi đặt **lập luận lý thuyết cạnh biểu đồ hoặc bảng kiểm chứng** của từng hạn chế. Kết luận theo kết quả thật và ghi hướng nghiên cứu gắn với từng hạn chế.
- [ ] Nếu có **hơn hai hạn chế** đã được chứng minh cả bằng lý thuyết và thực nghiệm, đưa **hai hạn chế nổi bật nhất** lên poster và ghi các hạn chế còn lại cùng bằng chứng trong README. [Quy tắc chọn nội dung poster](https://hcmus-cs-ta.github.io/lab-book/intro-ml/project/statement/empirics/)
- [ ] Đặt link W&B truy được từ từng kết quả thực nghiệm trên poster. Kiểm tra link khi đăng xuất, đối chiếu biểu đồ với run, ghi nguồn paper và dùng biểu đồ do nhóm tạo.
- [ ] Mở bản cuối trong PowerPoint, kiểm tra số slide, kích thước, hướng giấy, độ đọc được và link. Nộp **`10.pptx`** ở mục **Final Poster** và kiểm tra Moodle đã ghi nhận bài. Ảnh đính kèm xác nhận hạn nộp poster. Kiểm tra thông báo Moodle hoặc giảng viên để biết lịch workshop, địa điểm và yêu cầu in hoặc treo poster.
- [ ] Tập vấn đáp tại poster. Cả ba cần giải thích được vì sao từng hạn chế xuất hiện, đối chứng kiểm tra điều gì và kết quả cho phép kết luận trong điều kiện nào. [Hình thức thi cuối kỳ](https://hcmus-cs-ta.github.io/lab-book/intro-ml/project/statement/#the-final-oral-exam)

## 4. Lịch nội bộ đề xuất

| Ngày | Việc cần xong |
| --- | --- |
| **02/12** | Triển khai runner và config, chạy pilot seed 1. B xác nhận project W&B. |
| **03/12** | A rà log và đối chứng từ pilot. C chạy batch FINAL-01, B chạy batch FINAL-02. |
| **04/12** | Đối chiếu run, vẽ hình, viết giới hạn của kết luận và cập nhật README. B ghép poster, A và C rà lý thuyết và số liệu. |
| **05/12** | Cả nhóm duyệt bản A2, kiểm tra link public, tập vấn đáp và nộp sớm hơn hạn **23:59**. |

Poster chiếm **50% điểm project**. Repo, W&B và định dạng bài nộp được chấm **5%**. [Thang điểm chính thức](https://hcmus-cs-ta.github.io/lab-book/intro-ml/project/statement/#grading)
