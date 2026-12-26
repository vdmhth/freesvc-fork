# FreeSVC: train cho HT1 và HT2

Dùng **chung danh sách clip** với HQ-SVC: `scaling/splits/` ở đây là bản sao của `scaling/splits/`
trong fork HQ-SVC (`clips.tsv`, `singers.tsv`, `runs.json`, `runs/*.txt`). Thư mục này không lên git.

## Chạy trên Kaggle

1. `00_code` (bật internet): clone fork ở một commit cố định.
2. `01_prepare` (GPU): wav 24 kHz mono PCM16 và F0 RMVPE. `lead` cho mọi clip lead; `gt`, `pb` chỉ cần cho HT2.
3. `02_train` (GPU, mỗi run một notebook): `PILOT = True` chạy thử 300 bước. Bản thật tự dừng sau 11 giờ;
   gắn output cũ vào rồi chạy lại thì tiếp tục.

Danh sách clip là output `01_splits66` của fork HQ-SVC. Checkpoint và thư viện offline lấy từ
notebook `freesvc-offline-assets` đang có. Sửa code thì sửa trên git rồi chạy lại `00_code`.
Notebook sinh từ các file `.py`: `python scaling/kaggle/make_notebooks.py`.

## Công thức (`configs/config_scaling.yaml`)

| | |
|---|---|
| Khởi tạo | checkpoint FreeVC, như tác giả |
| LR | 2e-4, ×0,98 mỗi **15.000 bước** (epoch của tác giả: 225k bước / 15 epoch) |
| Batch | 16 |
| Số bước | 100k cho HT2, 250k cho HT1 |
| Sampling | `clip`: mỗi clip dùng đúng một lần mỗi epoch |

## Khác code cũ

Các thay đổi trong `train.py` chỉ bật qua config; config cũ vẫn chạy như trước, trừ F0.

- **F0**: code gốc đưa audio int16 vào RMVPE khi trích F0 để train, nhưng đưa audio [-1, 1] khi convert.
  Lớp `RMVPEF0Predictor` giờ chia audio số nguyên về [-1, 1], nên hai bên cùng thang. Thay đổi này áp dụng
  cho mọi config; F0 đã lưu từ trước phải trích lại nếu muốn cùng thang.
- **`train.lr_decay_steps`**: LR tính theo số bước, không phụ thuộc cỡ data, resume không lệch.
- **`train.sampling`**: code gốc của tác giả tính trọng số theo thứ tự CSV, nhưng dataset đã bị
  shuffle nên trọng số gán nhầm clip. Kết quả là không cân bằng ca sĩ, mà một số clip ngẫu nhiên
  bị lặp nhiều. `legacy` giữ hành vi cũ, `speaker` cân bằng đúng theo ca sĩ, `clip` lấy đều theo clip.
- **`train.snapshot_steps`**: trọng số G ở mỗi 25k bước, ở mốc cùng epoch với run tham chiếu và ở cuối.
- **`train.deadline_unix`**, **`train.reseed_on_resume`**: dừng đúng giờ; session sau không lặp lại batch của session đầu.
- ECAPA2 đọc từ biến môi trường `FREESVC_ECAPA2` thay cho đường dẫn Kaggle ghi cứng.

## Đầu ra

```
runs/<RUN>/run_info.json      cấu hình, seed, hash danh sách clip, commit
runs/<RUN>/STATUS.json        done | paused | failed
runs/<RUN>/G_*.pth, D_*.pth   bản mới nhất, để resume
runs/<RUN>/snapshots/G_*.pth  trọng số để đánh giá
```
