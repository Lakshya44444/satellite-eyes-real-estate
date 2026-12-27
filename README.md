# Satellite Eyes: House Prices from Tables and Satellite Images

A PyTorch model that predicts house prices by combining property data (size, grade, location) with a satellite image of each house. It is compared with tabular models on the same validation set.

**Task:** regression on 16,181 houses in the Seattle area, one 600x600 Mapbox image per house

## Results

All scores are R² on log price, on the same held-out 20% split (3,237 houses).

| Model | Input | R² |
|---|---|---|
| Voting ensemble (XGBoost, LightGBM, Random Forest) | 26 tabular features | **0.902** |
| ResNet18 + MLP fusion, last block fine-tuned | 21 tabular features + image | 0.885 |
| ResNet18 + MLP fusion, frozen backbone | 21 tabular features + image | 0.884 |

The ensemble has an RMSE of 0.168 (log price) and a mean absolute error of $64,686.

**What this shows:** the image branch did not beat the tabular ensemble. Location and size features already carry most of the signal, so the satellite image added little on this dataset.

The best epoch was chosen on this validation split, so the fusion scores are slightly optimistic.

## How it works

```mermaid
graph LR
    A["Satellite image<br/>resized to 224x224"] --> B["ResNet18<br/>512-d"]
    C["21 tabular features"] --> D["MLP<br/>64-d"]
    B --> E["Concatenate<br/>576-d"]
    D --> E
    E --> F["MLP 256, 64, 1"]
    F --> G["Log price"]
```

1. **Images:** `data_fetcher.py` downloads one zoom-18 image per house. It can resume, and it stops before the Mapbox free limit.
2. **Features:** log sizes, distance to the high-price centre, size compared with neighbours, sale month, and average price by zip code and by location cluster. Price averages are computed on the training split only, to avoid leakage.
3. **Training:** first with the ResNet18 backbone frozen, then with its last block unfrozen at a lower learning rate.
4. **Explanation:** Grad-CAM for the image branch, SHAP for an XGBoost model on the tabular features.

The submitted test predictions are a 50/50 average of the ensemble and the fusion model, in log price. This blend was not scored on the validation set.

## Run it

```bash
git clone https://github.com/Lakshya44444/satellite-eyes-real-estate
cd satellite-eyes-real-estate
pip install -r requirements.txt lightgbm shap
echo "MAPBOX_TOKEN=your_token_here" > .env
python main.py path/to/train.csv
```

Then run `notebook/preprocessing.ipynb`, followed by `notebook/model_training.ipynb`. The notebooks use local Windows paths, so change `DATA_PATH` and `IMAGE_DIR` first. The raw CSV and the images are not in the repository.

## Files

| Path | Content |
|---|---|
| `data_fetcher.py`, `main.py` | Mapbox image download |
| `notebook/preprocessing.ipynb` | Cleaning, exploration, feature engineering |
| `notebook/model_training.ipynb` | Tabular models, fusion model, SHAP, Grad-CAM |
| `notebook/processed_data/` | Processed splits, scalers, saved ensemble |
| `notebook/*.pth` | Trained fusion models |
| `notebook/24410015_final.csv` | Test predictions (5,404 houses) |
| `Rajiv_bhawan_24410015.pdf` | Project report |

## Next steps

- Score the blended model on a separate test split
- Test the image branch without zip code and price-average features, to measure what the images add

## Author

Lakshya Gupta, IIT Roorkee
