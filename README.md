# Lung CT classification with topology and texture

How much does persistent homology add to whole-slice texture features? This study compares 38 classifiers and feature configurations for benign, malignant and normal CT slices. The entropy hybrid classified 190 of 193 test images correctly, compared with 189 for texture alone and 184 for the CNN. The test set has been used before and patient overlap is unknown.

## Explore the study

- **[Executed notebook](Lung_CT_Method_Comparison.ipynb)** covers preprocessing, point clouds, cubical persistence, entropy, model training, grouped validation and held-out evaluation. Sections 6E and 9C evaluate the entropy extensions, including a check on distinct slices. Section 9B preserves the original 36-model comparison.
- **[Best by method](https://aneesh-pb.github.io/Topological-Data-Analysis-of-Lung-Tumor-Using-Machine-Learning-Models/#methods)** shows one leader each for hybrids, texture, direct entropy, layer-wise entropy, handcrafted features and CNN. The dashboard ranks by held-out macro-F1, breaking ties by accuracy. **By class** shows recall and **CV folds** shows the same six models on three grouped development folds.
- **[Interactive comparison](https://aneesh-pb.github.io/Topological-Data-Analysis-of-Lung-Tumor-Using-Machine-Learning-Models/)** runs on GitHub Pages. Use **Upload CT image** to preview one slice and compare predictions. The study tables below it also work without a scan. The CSV download contains aggregate test scores.
- **[Methods from the paper](https://aneesh-pb.github.io/Topological-Data-Analysis-of-Lung-Tumor-Using-Machine-Learning-Models/#paper-methods)** shows the highest published accuracy in each of the four families in Tables 6–8, 12 and 13, breaking ties by published F1. Local scores use the same method, classifier and point limit as the published row.

Choose **CT predictions** in this section to see only the selected paper methods on the current sample or upload. Predictions come from the locally trained adaptations. The authors’ published scores never enter the prediction calculation.

## Compare a CT slice

Select **Benign**, **Malignant** or **Normal** under [Try a sample](https://aneesh-pb.github.io/Topological-Data-Analysis-of-Lung-Tumor-Using-Machine-Learning-Models/#samples) to run the models without a file. Each example uses the same preprocessing, feature extraction and inference as an upload. The dataset label appears below the preview with the number of displayed predictions that match it. Changing the filter updates that count. These examples illustrate individual decisions and cannot estimate performance.

The three 512 × 512 JPEGs in `docs/samples/` come from the quality-screened test partition. They use the project's background-processed versions of the IQ-OTH/NCCD images. We renamed the copies and preserved their pixels. The model worker receives pixels, dimensions and the list of selected models. It never receives the sample’s label.

**Sample attribution.** Hamdalla Alyasriy and Muayed AL-Huseiny, [The IQ-OTH/NCCD lung cancer dataset, version 4](https://doi.org/10.17632/bhmdr45bh2.4), Mendeley Data, 2023. The examples are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Related studies include [Al-Yasriy et al. (2020)](https://doi.org/10.1088/1757-899X/928/2/022035) and [Kareem et al. (2021)](https://doi.org/10.11591/ijeecs.v21.i3.pp1731-1738).

### Use your own export

Select or drag in an opaque, single-frame 8-bit JPEG or PNG, at least 512 pixels on both sides, up to 16 megapixels and 20 MiB. DICOM and volumetric files are unsupported. Use an exported whole CT slice. The quality checks screen resolution, contrast, noise, blur and missing signal. They cannot confirm an image is a lung CT.

The page runs preprocessing and inference inside a browser worker. Image pixels, filenames and predictions stay on the device. The first analysis fetches approximately 21 MB of model data from GitHub Pages. The preview shows the normalized whole slice. Choose **Best by method** for the six local leaders or **Best in the paper** for the four published leaders. The same models are used for every scan. The two 1-NN extensions show the single closest neighbor’s vote. All other rows show class probabilities. **Cancel** stops the computation and **Clear** removes the image and results.

Scores are uncalibrated. Models share data and can agree on an incorrect prediction. Browser image decoding and numerical rounding can differ across platforms. This is a research demonstration with no clinical use.

The JavaScript inference engine matched the Python class predictions for all 7,334 model–image pairs on the 193 held-out images using the same decoded pixels. The largest absolute probability difference was below 0.000002. This checks numerical agreement with the research pipeline. To repeat the check after running the notebook and exporting the browser bundle, install Node.js and run `python tests/verify_browser.py`.

For local use, [download the comparison branch](https://github.com/Aneesh-PB/Topological-Data-Analysis-of-Lung-Tumor-Using-Machine-Learning-Models/archive/refs/heads/codex/lung-ct-comparison.zip) and run `python -m http.server 8010 --bind 127.0.0.1 --directory docs` from its root. Open [localhost](http://127.0.0.1:8010/) in a current browser. Opening `docs/index.html` directly supports the aggregate tables only. GitHub Pages serves `docs/` from `codex/lung-ct-comparison`.

## Results on the same 193 images

| Family leader | Correct | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Entropy hybrid, 1-NN | 190 | 98.45% | 98.12% |
| Texture alone, 3-NN | 189 | 97.93% | 96.41% |
| Direct entropy profile, 1-NN | 188 | 97.41% | 95.27% |
| Layer-wise entropy, 1,000 points, KNN | 184 | 95.34% | 91.48% |
| CNN | 184 | 95.34% | 90.89% |
| Handcrafted features, Random Forest | 182 | 94.30% | 89.05% |

The hybrid family includes models that combine topology and texture. The direct family includes both global and multiscale entropy. All point limits compete within one layer-wise family. The rankings summarize previously evaluated models and use test scores to choose the displayed rows. The downloadable CSV retains all 38 configurations.

### Why direct entropy changed

The original KNN uses two global entropy values. It classified only 2 of 21 benign test images correctly. We could not reproduce the 95.91% accuracy in Table 6 of [Jose et al.](https://doi.org/10.3390/appliedmath6060095). The direct entropy profile keeps 1,344 entropy values from those same diagrams by grouping births and deaths into intensity bins of width 1, 4 and 16. The entropy hybrid combines the finest-scale profile with 3,000-point layer-wise entropy and texture. Both are local 1-NN extensions.

| Three grouped development folds | Pooled accuracy | Pooled macro-F1 |
| --- | ---: | ---: |
| Direct entropy, 7-NN | 80.39% | 66.59% |
| Direct entropy profile, 1-NN | 96.71% | 93.86% |
| Entropy hybrid, 1-NN | 97.89% | 96.03% |
| CNN | 91.84% | 85.99% |

These development comparisons informed the choice of features and neighbors. The CNN used a separate inner validation split in each outer fold. On the 193 test images, switching from the CNN to the entropy hybrid corrected seven errors and introduced one. Counting each of the 186 distinct test slices once gave 183 correct for the hybrid, 181 for the direct profile and 178 for the CNN. Confirmation requires an independent patient-level cohort.

### Earlier hybrid experiments

The original hybrid joins 30 texture, 96 cubical and 512 layer-wise features. Grouped development validation selected 30 texture, 16 cubical and 32 layer-wise features for the optimized model. The respective weights on mean squared distances were 1, 2 and 0.5. Switching from the original hybrid fixed three errors and introduced four. Switching from texture alone fixed one error and introduced four.

## Evaluation design

- The source set contained 1,073 images. An initial split grouped identical decoded images. Screening excluded 120 files, leaving 760 development images and 193 test images. The latter contained 186 distinct slices, including repeated files in the reported scores.
- Normalized, quality-screened 512 × 512 whole slices retain the background. The CNN uses a 100 × 100 copy. Layer-wise Vietoris–Rips persistence uses a 12-pixel cutoff and five point limits. The seven earlier project pipelines use distance-weighted 3-NN.
- Three outer folds and three inner folds evaluated the tuning procedure. Final settings used only development data. Macro-F1 gives each class equal weight. In the exported CSV, `corrected`, `regressed` and `both_wrong` count changed decisions when switching from the listed method to the optimized hybrid.
- This is exploratory, image-level research. The same test set informed earlier comparisons. Without patient identifiers, slices from a patient may occur in multiple partitions. Clinical use would require independent patient-level validation.

The paper-style models adapt [Jose et al. (2026), *Layer-Wise Persistent Entropy of CT Scan Point Clouds for Lung Tumor Classification*](https://doi.org/10.3390/appliedmath6060095). The **Methods from the paper** section displays the authors’ figures separately because preprocessing, cohort, sampling and metric definitions differ.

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

Select **Restart Kernel and Run All Cells**. The first run extracts features and trains the CNN four times, once for the test comparison and once for each development fold. Later runs reuse matching caches. Hardware and numerical library differences can affect the CNN. The helper modules in `lung_tda/` must stay alongside the notebook. Section 11 refreshes `docs/results.js` from the aggregate report.

### Browser model data

The public `docs/models-v1.bin` and `docs/profiles-v1.bin` files contain training descriptors and class labels for the 760 development examples required by nearest-neighbor prediction, scaling parameters, feature weights, tree and SVM parameters, and CNN weights. It excludes scans, names, file paths, hashes, test labels and per-image test predictions. **Derived training records are publicly downloadable.** Check permission to share these data before publishing a new bundle.

To refresh the bundle after running Section 11, execute the optional export shown at the end of the notebook. The JavaScript implementation expects the saved feature definitions, point limits and 12-pixel cutoff. Keep original scans, Python model files, private predictions and caches local. Leave `SHOW_EXAMPLES = False` in public copies and check saved outputs before publishing.
