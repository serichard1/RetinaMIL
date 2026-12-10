# RetinaMIL: detection of AMD clinical signs from color fundus photographs and OCT volumes

This repository contains the code of my thesis *"Deep Learning for computer-assisted grading of
retinal images: application to Age-related Macular Degeneration"*, which will be freely available at: `I will update this link when the defense mauscript will be published`.

**Work in progress** Please note that this repository is still under construction ! (and the model's outputs may not be used for diagnosis).

https://github.com/user-attachments/assets/3b9f192a-bbd0-444e-832f-3bd440de5137

- The interface (`application/`) was written by Julien Gauzère, during an internship in early 2026.
- The model code (`retinamil/`) was written by myself, to implement RetinaMIL as described
in my thesis 

--> As of 28/11/2026, the code is functional, but work is still needed, and several parts
of it will be refined in the coming months (and also as the application is tested by epidemiologists).

## Clinical signs that are detected by RetinaMIL

- Intermediate soft drusen (63–125 µm)
- Large distinct soft drusen (≥125 µm)
- Large indistinct soft drusen (≥125 µm)
- Reticular drusen
- Soft drusen area
- Hyperpigmentation
- Hypopigmentation
- Geographic atrophy
- Neovascular AMD
- Soft drusen OCT
- Reticular drusen OCT

Contribution maps are displayed for each sign, indicating which patches are effectively used by the model to make its decision. Please note that for OCT, the patches are in 3D but the contribution map are shown on the B-scans (in 2D). Each 3D OCT patch has a depth of 3 B-scans. So, when reviewing the B-scan contribution maps, take into consideration that a patch with high contribution on a given B-scan might be activated by its adjacent B-scans.

## Installation

Requirements:
- Python 3.9 or later (tested with Python 3.9)
- NVIDIA GPU (2GB memory is used for one inference). If the GPU is not available, the model will still run fine, but it will take longer.

### 1. Download the weights

Download all the pretrained weights of RetinaMIL (about 640 MB in total) from here: [HugginFace repo](https://huggingface.co/serichard8794/RetinaMIL/tree/main)
, and place them in the [`weights/`](weights/) folder.

### 2. Install the dependencies

**Linux**

```bash
git clone https://github.com/serichard1/RetinaMIL.git
cd RetinaMIL_interface
conda create -n retinamil python=3.9 -y
conda activate retinamil
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

(We used and tested using conda, but a `python -m venv .venv` environment should work just as well.)

**Windows**

```bat
git clone https://github.com/serichard1/RetinaMIL.git
cd RetinaMIL_interface
conda create -n retinamil python=3.9 -y
conda activate retinamil
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Launching the interface

From the root of the repository:

```bash
python -m application.main
```

Everything that can be tuned (hyperparameters) is in one file, [`config.py`](config.py), at the root of the repository.

## Running the models without the interface

It is also possible to do run inferences without using the interface:
```python
from retinamil import RetinaMIL, SharedRetinaMIL

model = SharedRetinaMIL()
result = model({"fundus_path": "sample_img/adam_example.jpg"})
print(result["probabilities"])
print(result["attention"])
```

To do several images at once (batch inference) and show metrics on them, use [`retinamil/scripts/evaluate.py`](retinamil/scripts/evaluate.py). The model chosen in `config.py` (`MODEL`) is then used to do inferences on every
examination of a CSV file: one row per examination, with the columns `image_id`, `cfp_path` (fundus image) and
`oct_path` (folder of B-scans), either of which can be empty, and paths relative to the CSV file. An example is provided [`retinamil/csv_example.csv`](sample_img/csv_example.csv).

```bash
python -m retinamil.scripts.evaluate sample_img/csv_example.csv --out predictions.csv
```

## Input data

- **CFP**: one image (`.tif`, `.png`, `.jpg`, ...). An example is provided in
  [`sample_img/adam_example.jpg`](sample_img/adam_example.jpg).
- **OCT**: a folder of B-scans (`img_0.tiff`, `img_1.tiff`, ...). By default, the model takes 18
  B-scans, as during training.

When the images follow the convention below, importing one modality automatically finds the other:

```
<any folder>/
├── CFP/
│   └── 32505-AL1-M-OD.tif        CFP
└── OCT/
    └── 32505-AL1-M-OD/           folder of OCT B-scans, named like the fundus image (without extension)
        ├── img_0.tiff
        ├── img_1.tiff
        └── ...
```

## Outputs

```
my_project/
├── results.csv          one row per examination: named with {image_id} then pred_{label} and prob_{label} for each sign
│                        
├── 10049-AL1-M-OD/      one folder per examination, named with {image_id}.
│   ├── image/           copy of the CFP, and image/oct/ with the OCT B-scans
│   └── patches.json     the corresponding contribution maps
└── 10069-AL2-M-OD/
    └── ...
```

## TODOS (=future functionnalities)

- [ ] Compute the AMD stage from the predictions
- [ ] Support batch processing from within the interface
- [ ] Conduct a user study and collect clinicians feedback
- [ ] Allow the user to accept or reject each prediction, and save it as a new groundtruth for future training (semi-automatic annotation tool?)
