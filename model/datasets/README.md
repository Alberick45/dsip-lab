# Datasets for DSIP Lab

Public image datasets for the three project topics: **malaria**, **breast cancer** and **tuberculosis**.
The images themselves are not stored in git. This folder holds the catalogue and a download helper.
Downloads go to `model/data/raw/<id>/`, which git ignores.

```bash
cd model
python datasets/fetch.py list                    # everything, or: list malaria
python datasets/fetch.py get busi malaria_cells_nlm
python datasets/fetch.py get --all-scripted tuberculosis
```

`fetch.py` downloads the **Kaggle** (needs `pip install kaggle` and `~/.kaggle/kaggle.json`) and **direct-URL**
datasets for you. For the rest it prints the page to open; unzip into `data/raw/<id>/`.
The same list in machine-readable form is [`datasets.yaml`](datasets.yaml).

**Access** column: *open* = no login, *Kaggle* = free account, *register* = free account on the host,
*credentialed* = approval needed, *request* = ask the owners.
**Link check** (2026-11-29): ✅ page reachable; ⚠️ the site refused my scripted request (403), so open it in a browser.
A reachable page does not prove the download works.

## Best picks for detection

If your group is doing **detection** (boxes around each lesion), start with these. Each has a ready-made config.

| Disease | Dataset | Why | Prepare it | Config |
|---|---|---|---|---|
| Malaria | `bbbc041` | Boxes for about 80,000 cells in 1,364 smears, with an official test set from a different microscope | `dsip convert-bbbc041 --src data/raw/bbbc041` | `malaria_detection.yaml` |
| Malaria | a Roboflow set (`roboflow_*`) | Already YOLO format, so no conversion; good for a quick first run | export as "YOLOv8", unzip into `data/raw/` | `malaria_detection.yaml` |
| Breast cancer | `busi` | Small (780 images) and quick to train. It has masks instead of boxes, and the converter turns each mask blob into a box | `dsip convert-busi --src data/raw/busi/Dataset_BUSI_with_GT` | `breast_ultrasound_detection.yaml` |
| Tuberculosis | `tbx11k` | The only large TB set with boxes (11,200 chest X-rays) | `dsip convert-tbx11k --src data/raw/TBX11K` | `tb_detection.yaml` |

Mammography detection (`vindr_mammo`, `cbis_ddsm_*`) is possible but has no converter yet: VinDr-Mammo needs credentialed access and both use DICOM files. BUSI and TBX11K have no patient IDs in the file names, so their splits are random per image. Scores will be optimistic, and your report should say so.

## Malaria (blood smears)

| id | What it is | Task | Access | Link | Check | Ready-made config |
|---|---|---|---|---|---|---|
| `malaria_cells_kaggle` | 27,558 single-cell crops, parasitized vs uninfected | classify | Kaggle | [page](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria) | ✅ | `malaria_cells.yaml` |
| `malaria_cells_nlm` | Same cell crops straight from NIH (about 353 MB zip) | classify | open | [page](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html) | ✅ | `malaria_cells.yaml` |
| `malaria_nlm_screener` | NLM Malaria Screener (P. vivax and P. falciparum) | detect / classify | open | [page](https://www.lhncbc.nlm.nih.gov/LHC-downloads/mobile-app.html) | ✅ | |
| `malaria_tfds` | TensorFlow Datasets copy, one line of code | classify | open | [page](https://www.tensorflow.org/datasets/catalog/malaria) | ✅ | |
| `bbbc041` | P. vivax smears with bounding boxes (about 2.3 GB zip) | detect | open | [page](https://bbbc.broadinstitute.org/BBBC041) | ✅ | `malaria_detection.yaml` after converting boxes to YOLO |
| `malariasd` | Infected cells by parasite stage | classify | register | [page](https://ieee-dataport.org/documents/malariasd-malaria-infected-cell-images-dataset) | ✅ | |
| `malaria_stage_zenodo` | Malaria stage classifier (about 445 MB) | classify | open | [page](https://zenodo.org/record/6866337) | ⚠️ | |
| `roboflow_malaria_cells_anas` | Roboflow malaria-cells | detect | register | [page](https://universe.roboflow.com/anas-islss/malaria-cells-g0etr) | ⚠️ | `malaria_detection.yaml` |
| `roboflow_malaria_cells_scunet` | Roboflow malaria-cells | detect | register | [page](https://universe.roboflow.com/scunetdatatestsets/malaria-cells-22ccq) | ⚠️ | `malaria_detection.yaml` |
| `roboflow_malaria_original_engbenard` | Roboflow original-malaria-cell-images | detect | register | [page](https://universe.roboflow.com/engbenard/original-malaria-cell-images) | ⚠️ | `malaria_detection.yaml` |
| `roboflow_malacell` | Roboflow malacell | detect | register | [page](https://universe.roboflow.com/diary/malacell) | ⚠️ | `malaria_detection.yaml` |
| `roboflow_malaria_thesis` | Roboflow malaria, version 4 | detect | register | [page](https://universe.roboflow.com/thesis-op3m2/malaria-wcux6/dataset/4) | ⚠️ | `malaria_detection.yaml` |

Roboflow sets export as "YOLOv8" format, which `malaria_detection.yaml` expects.

## Breast cancer

### Mammography

| id | What it is | Access | Link | Check |
|---|---|---|---|---|
| `cbis_ddsm_kaggle` | CBIS-DDSM, Kaggle copy | Kaggle | [page](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset) | ✅ |
| `cbis_ddsm_tcia` | CBIS-DDSM, original on TCIA | open | [page](https://www.cancerimagingarchive.net/collection/cbis-ddsm/) | ✅ |
| `vindr_mammo` | VinDr-Mammo | credentialed | [page](https://physionet.org/content/vindr-mammo/1.0.0/) | ✅ |

Also public but with no verified link yet, so search the names: MIAS, INbreast, OPTIMAM (OMI-DB), CSAW, NYU Breast Cancer Screening Dataset, BCDR. INbreast, OPTIMAM, NYU and CSAW need an access request.

### Ultrasound

| id | What it is | Access | Link | Check | Ready-made config |
|---|---|---|---|---|---|
| `busi` | BUSI, 780 images (normal, benign, malignant) with masks | Kaggle | [page](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) | ✅ | `breast_ultrasound.yaml` |
| `busi_paper` | Paper describing BUSI | open | [page](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6906728/) | ✅ | |
| `breast_lesions_usg` | BrEaST, curated and annotated | open | [page](https://www.cancerimagingarchive.net/collection/breast-lesions-usg/) | ✅ | |
| `ultrasound_review` | Review listing more ultrasound sets (OASBUD, NCID, ...) | open | [paper](https://arxiv.org/pdf/2304.06662) | ✅ | |

### Histopathology

| id | What it is | Access | Link | Check | Ready-made config |
|---|---|---|---|---|---|
| `breast_histopathology_idc` | IDC patches, 277,524 patches from 279 patients | Kaggle | [page](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images) | ✅ | `breast_histopathology_idc.yaml` |
| `breakhis` | BreakHis | register | [page](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) | ✅ | |
| `bach_iciar2018` | BACH, ICIAR 2018 challenge | register | [page](https://iciar2018-challenge.grand-challenge.org/) | ✅ | |
| `histopathology_review` | Review with a table of datasets and download links | open | [paper](https://arxiv.org/pdf/2003.12255) | ✅ | |

## Tuberculosis (chest X-rays)

| id | What it is | Task | Access | Link | Check |
|---|---|---|---|---|---|
| `tb_nlm` | NLM Montgomery (138 images) and Shenzhen (662 images) | classify | open | [folder](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/) | ⚠️ |
| `shenzhen_annotations` | Shenzhen lung-abnormality masks | segment | open | [page](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/Annotations/index.html) | ✅ |
| `tbx11k` | TBX11K, 11,200 images with bounding boxes (largest) | detect / classify | open (Google Drive or Baidu zip, linked from the GitHub page) | [GitHub](https://github.com/yun-liu/Tuberculosis) | ✅ |
| `tb_kaggle_database` | About 700 TB and 3,500 normal, several sources combined | classify | Kaggle | [page](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset) | ✅ |
| `shenzhen_kaggle` | Shenzhen, Kaggle copy | classify | Kaggle | [page](https://www.kaggle.com/datasets/raddar/tuberculosis-chest-xrays-shenzhen) | ✅ |
| `montgomery_kaggle` | Montgomery, Kaggle copy | classify | Kaggle | [page](https://www.kaggle.com/datasets/raddar/tuberculosis-chest-xrays-montgomery) | ✅ |
| `tb_portals` | TB Portals (NIAID), CXR and CT plus clinical data | classify | request | [page](https://tbportals.niaid.nih.gov/) | ✅ |

For TB **detection** use TBX11K (`configs/tb_detection.yaml`). Montgomery and Shenzhen only have image-level labels, so they suit classification, not detection. They are small, so combine them or use TBX11K to train a deep model.

## Rules for using these in your report

- **Split by patient, not by image.** Images from one patient are highly correlated, and splitting by image inflates test accuracy. The malaria cell file names start with the patient ID; see `group_pattern` in `configs/malaria_cells.yaml`.
- **Check each licence** and cite the dataset in your report. Several sets need registration or approval and must not be redistributed, which is another reason the images stay out of git.
- **Learning only.** Models trained on these are not medical devices.
