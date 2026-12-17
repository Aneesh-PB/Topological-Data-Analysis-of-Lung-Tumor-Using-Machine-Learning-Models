# Lung CT classification with topology and texture

How much does persistent homology add to whole-slice texture features? This study compares 36 classifiers and feature configurations for benign, malignant and normal CT slices. The optimized hybrid led the five-way grouped development comparison. Texture alone scored highest on the shared test set.

## Explore the study

- **[Executed notebook](Lung_CT_Method_Comparison.ipynb)** covers preprocessing, point clouds, cubical persistence, entropy, model training, grouped validation and held-out evaluation. Section 9B contains the complete ranking and confusion matrices.
- **[Interactive comparison](https://aneesh-pb.github.io/Topological-Data-Analysis-of-Lung-Tumor-Using-Machine-Learning-Models/)** runs on GitHub Pages. Use **Upload CT image** to preview one slice and compare predictions. The study tables below it also work without a scan. The CSV download contains aggregate test scores.
- **[Methods from the paper](https://aneesh-pb.github.io/Topological-Data-Analysis-of-Lung-Tumor-Using-Machine-Learning-Models/#paper-methods)** shows the four methods in Table 14 of Jose et al. Switch to the 17 test configurations in Tables 6–8, 12 and 13 or the five KNN point limits from Table 9. Published and local scores appear in separate columns. The KNN comparison uses five-fold estimates on development data.

Choose **CT predictions** in this section to see only the selected paper methods on the current sample or upload. Predictions come from the locally trained adaptations. The authors’ published scores never enter the prediction calculation.

## Compare a CT slice

Select **Benign**, **Malignant** or **Normal** under [Try a sample](https://aneesh-pb.github.io/Topological-Data-Analysis-of-Lung-Tumor-Using-Machine-Learning-Models/#samples) to run the models without a file. Each example uses the same preprocessing, feature extraction and inference as an upload. The dataset label appears below the preview with the number of displayed predictions that match it. Changing the filter updates that count. These examples illustrate individual decisions and cannot estimate performance.

The three 512 × 512 JPEGs in `docs/samples/` come from the quality-screened test partition. They use the project's background-processed versions of the IQ-OTH/NCCD images. We renamed the copies and preserved their pixels. The model worker receives pixels and image dimensions only.

**Sample attribution.** Hamdalla Alyasriy and Muayed AL-Huseiny, [The IQ-OTH/NCCD lung cancer dataset, version 4](https://doi.org/10.17632/bhmdr45bh2.4), Mendeley Data, 2023. The examples are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Related studies include [Al-Yasriy et al. (2020)](https://doi.org/10.1088/1757-899X/928/2/022035) and [Kareem et al. (2021)](https://doi.org/10.11591/ijeecs.v21.i3.pp1731-1738).

### Use your own export

Select or drag in an opaque, single-frame 8-bit JPEG or PNG, at least 512 pixels on both sides, up to 16 megapixels and 20 MiB. DICOM and volumetric files are unsupported. Use an exported whole CT slice. The quality checks screen resolution, contrast, noise, blur and missing signal. They cannot confirm an image is a lung CT.

The page runs preprocessing and inference inside a browser worker. Image pixels, filenames and predictions stay on the device. The first analysis fetches an approximately 18 MB bundle from GitHub Pages. The preview shows the normalized whole slice. Choose **All 36 configurations** to see every model’s predicted class and probability for benign, malignant and normal. The main view shows nine comparisons. **Cancel** stops the computation and **Clear** removes the image and results.

Scores are uncalibrated. Models share data and can agree on an incorrect prediction. Browser image decoding and numerical rounding can differ across platforms. This is a research demonstration with no clinical use.

The JavaScript inference engine matched the Python class predictions for all 6,948 model–image pairs on the 193 held-out images using the same decoded pixels. The largest absolute probability difference was below 0.000002. This checks numerical agreement with the research pipeline. To repeat the check after running the notebook and exporting the browser bundle, install Node.js and run `python tests/verify_browser.py`.

For local use, [download the comparison branch](https://github.com/Aneesh-PB/Topological-Data-Analysis-of-Lung-Tumor-Using-Machine-Learning-Models/archive/refs/heads/codex/lung-ct-comparison.zip) and run `python -m http.server 8010 --bind 127.0.0.1 --directory docs` from its root. Open [localhost](http://127.0.0.1:8010/) in a current browser. Opening `docs/index.html` directly supports the aggregate tables only. GitHub Pages serves `docs/` from `codex/lung-ct-comparison`.

## Results on the same 193 images

| Method | Correct | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Texture alone | 189 | 97.93% | 96.41% |
| Original hybrid | 187 | 96.89% | 94.38% |
| Optimized hybrid | 186 | 96.37% | 93.11% |
| Selection only | 186 | 96.37% | 92.88% |
| Weighting only | 185 | 95.85% | 92.46% |
| Cubical TDA + texture | 184 | 95.34% | 91.48% |
| Layer-wise entropy, 1,000 points, KNN | 184 | 95.34% | 91.48% |
| CNN | 184 | 95.34% | 90.89% |
| Grid Ripser + texture | 175 | 90.67% | 82.35% |

The original hybrid joins 30 texture, 96 cubical and 512 layer-wise features. Grouped development validation selected 30 texture, 16 cubical and 32 layer-wise features for the optimized model. The respective weights on mean squared distances were 1, 2 and 0.5. Switching from the original hybrid fixed three errors and introduced four. Switching from texture alone fixed one error and introduced four.

## Evaluation design

- The source set contained 1,073 images. An initial split grouped identical decoded images. Screening excluded 120 files, leaving 760 development images and 193 test images. The latter contained 186 distinct slices, including repeated files in the reported scores.
- Normalized, quality-screened 512 × 512 whole slices retain the background. The CNN uses a 100 × 100 copy. Layer-wise Vietoris–Rips persistence uses a 12-pixel cutoff and five point limits. The seven project pipelines use distance-weighted 3-NN.
- Three outer folds and three inner folds evaluated the tuning procedure. Final settings used only development data. Macro-F1 gives each class equal weight. In the exported CSV, `corrected`, `regressed` and `both_wrong` count changed decisions when switching from the listed method to the optimized hybrid.
- This is exploratory, image-level research. The same test set informed earlier comparisons. Without patient identifiers, slices from a patient may occur in multiple partitions. Clinical use would require independent patient-level validation.

The paper-style models adapt [Jose et al. (2026), *Layer-Wise Persistent Entropy of CT Scan Point Clouds for Lung Tumor Classification*](https://doi.org/10.3390/appliedmath6060095). The **Published results** tab displays the authors’ figures separately because preprocessing, cohort, sampling and metric definitions differ.

## Reproduce the analysis

Use Python 3.12 and run the following commands from the repository root, with a fresh virtual environment activated.

```sh
python -m pip install -r requirements.txt
python -m jupyter lab Lung_CT_Method_Comparison.ipynb
```

To rerun, supply the original exported images locally in the following layout. The code accepts `Benign cases` as an alternative spelling. Reproducing the saved split requires the original image collection and file ordering.

```text
Images/
  Bengin cases/
  Malignant cases/
  Normal cases/
```

Select **Restart Kernel and Run All Cells**. The first run extracts features and trains the CNN. Later runs reuse matching caches. Hardware and numerical library differences can affect the CNN. The helper modules in `lung_tda/` must stay alongside the notebook. Section 11 refreshes `docs/results.js` from the aggregate report.

### Browser model data

The public `docs/models-v1.bin` file contains training descriptors and class labels for the 760 development examples required by nearest-neighbor prediction, scaling parameters, feature weights, tree and SVM parameters, and CNN weights. It excludes scans, names, file paths, hashes, test labels and per-image test predictions. **Derived training records are publicly downloadable.** Check permission to share these data before publishing a new bundle.

To refresh the bundle after running Section 11, execute the optional export shown at the end of the notebook. The JavaScript implementation expects the saved feature definitions, point limits and 12-pixel cutoff. Keep original scans, Python model files, private predictions and caches local. Leave `SHOW_EXAMPLES = False` in public copies and check saved outputs before publishing.
