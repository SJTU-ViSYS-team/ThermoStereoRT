### KAIST MS2 dataset layout

This repository does **not** include the dataset. Place the MS2 dataset at:

- `datasets/MS2dataset/`

References:

- Dataset page: `https://sites.google.com/view/multi-spectral-stereo-dataset`
- Official tools repo: `https://github.com/UkcheolShin/MS2-MultiSpectralStereoDataset`

Expected structure (minimum):

- `datasets/MS2dataset/`
  - `sync_data/<Seq name>/{rgb,nir,thr}/img_left/*.png`
  - `sync_data/<Seq name>/{rgb,nir,thr}/img_right/*.png`
  - `sync_data/<Seq name>/calib.npy`
  - `proj_depth/<Seq name>/{rgb,nir,thr}/depth_filtered/*.png`
  - `train_list.txt`
  - `val_list.txt`
  - `test_day_list.txt` / `test_night_list.txt` / `test_rainy_list.txt`

If your local filenames do not match the split lists, update the `*_list.txt` files accordingly.

You can also store MS2 anywhere and pass `--ms2_root /path/to/MS2dataset` at runtime.
