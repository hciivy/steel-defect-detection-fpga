# Dataset

The project uses NEU-DET by Kechen Song and Yunhui Yan: 1800 grayscale images of 200×200 pixels, 300 for each of 6 defect classes, with bounding boxes in Pascal VOC XML.

Download it from the [NEU surface defect database page](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm) and unpack it here:

```
data/NEU-DET/IMAGES/*.jpg
data/NEU-DET/ANNOTATIONS/*.xml
```

Then, from the `python/` folder:

```
python neu_det_grid_pipeline.py --ann-dir ../data/NEU-DET/ANNOTATIONS
python task3_baseline_svm_rf.py --img-dir ../data/NEU-DET/IMAGES --block-labels-csv block_labels.csv
python ablation_features.py --img-dir ../data/NEU-DET/IMAGES
python task4b_hw_fixed_features.py --img-dir ../data/NEU-DET/IMAGES
```

The dataset is not included in this repository. `python/samples/` holds 12 test images for the demo.
