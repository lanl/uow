# uow


Code and scripts for the **Aerial imagery dataset of lost oil wells** paper. 

Files description:

getwells_metadata_paper.py - gather metadata from decimal coordinates using m2m USGS api; output is pkl metadata file

positive_selenium_download.py - download NAIP USGS images using Selenium

result_df_box.pkl - pre-saved dataset with computed bounding boxes where wells are

run_positive_script - example of how to submit a job to download images

# ml_classification

The `ml_classification/` directory supports **Machine learning models to identify undocumented hydrocarbon wells from aerial imagery**, extending **Aerial imagery dataset of lost oil wells** through nationwide/state-specific CNN evaluation and class-imbalance experiment modes.

### Files

| File | Purpose |
| --- | --- |
| `main_worker.py` | Selects the state/model, trains models, and saves evaluation metrics and training histories. |
| `model1.py` | CNN architectures and attention-model constructors. |
| `model2.py` | Additional attention-model definitions imported by the training code. |
| `train_utils.py` | Training/test loops, prediction collection, classification metrics, and attention-figure generation. |
| `training_utils.py` | Model initialization, optimization, validation-based checkpoint selection, early stopping, and evaluation-result saving. |
| `wds_dataloader.py` | Reads PNG/JSON archives, normalizes images, and probabilistically downsamples the majority class. |
| `wds_dataloader_unbalanced.py` | Loads data without class downsampling, using PyTorch batching. |
| `get_confusion.py` | Loads a checkpoint and generates a confusion-matrix CSV and ROC/AUC plots. |
| `att_visual.py` | Generates attention figures from a trained attention model. |
| `attn_plot.py` | Draws attention overlays; also required through imports during training. |
| `plot_utils.py` | Saves metric CSVs, training histories, and loss/accuracy/F1/recall plots. |
| `utils.py` | Random seeds, directory creation, parameter counting, and other helpers. |
| `process_raw_data_into_wds.py` | Converts TIFF imagery and metadata pickles into split PNG/JSON samples and archives. |
| `utils_for_process_raw.py` | TIFF-listing and image-conversion helpers for preprocessing. |
| `process_raw_data_into_wds_only_positive.py` | Optional positive-only preprocessing variant. |
| `run_script`, `run_attn`, `generate_slurm_jobs` | Slurm launcher templates; cluster settings and environment names require configuration. |

### Setup and data

Run the following commands from `ml_classification/`. Training/evaluation imports require:

```bash
python -m pip install torch torchvision numpy pandas scikit-learn matplotlib Pillow tqdm webdataset opencv-python
```

Configure data, weight, checkpoint, and output paths before running. Loaders expect `<state>_{train,val,test}.tar.gz` archives pairing PNGs with JSON fields `ground_truth`, `stateId`, `latitude`, and `longitude`. Skip preprocessing if prepared archives exist. Otherwise, provide `positive_wells/`, `neg_wells/`, and `ground_truth/{positive_df,negative_df}.pkl`, then configure the image root:

```bash
python process_raw_data_into_wds.py
```

### Training experiments

Select the loader import and `loss_fn` in `main_worker.py`:

| Experiment | Import | Loss |
| --- | --- | --- |
| Original distribution | `from wds_dataloader_unbalanced import load_data` | `BCEWithLogitsLoss()` |
| Downsampling | `from wds_dataloader import load_data` | `BCEWithLogitsLoss()` |
| Focal loss | `from wds_dataloader_unbalanced import load_data` | `FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')` |

The supplied selection is downsampling/BCE; regimes are changed in the source. Set `attention_flag = model_name.endswith('_attention')` before training.

```bash
python main_worker.py --current_state_name TX --model_name vgg13_bn_attention
```

Other principal models: `regnet_y_400mf`, `resnet50`, `vgg13_bn`. States: CA, NM, OK, PA, TX. Nationwide data require separately prepared archives.

After selecting focal loss in the source, its parameters can be passed as follows:

```bash
python main_worker.py --current_state_name TX --model_name vgg13_bn_attention --alpha 0.25 --gamma 2.0
```

Alpha/gamma affect focal loss only. Training writes metric CSVs and prediction pickles to `metrics/`, histories/plots to `loss_history/`, and a checkpoint to the configured path.

### Evaluation and attention plots

After configuring paths and a matching checkpoint:

```bash
python get_confusion.py --current_state_name TX --model_name vgg13_bn_attention --case balanced
python att_visual.py
```

`--case` names checkpoint/output directories, without selecting the regime. Match loader and checkpoint paths, update figure paths, and create output directories. Set state/model inside `att_visual.py`; pass `device` to checkpoint loading for CPU use.





Approval numbers O# (O4743) UOW dataset and O# (O4742) UOW detection.

© 2024. Triad National Security, LLC. All rights reserved. This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.

This program is Open-Source under the BSD-3 License.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
