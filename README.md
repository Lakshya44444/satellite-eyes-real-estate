# Rajiv Intra-Bhawan Hackathon 2026: Multimodal Real Estate Valuation

A machine learning project developed for the Rajiv Intra-Bhawan Hackathon 2026 that predicts property market values by combining tabular housing data with satellite imagery to capture neighborhood characteristics.

**Submitted by**: Rajiv  
**Project Type**: Data Science & Machine Learning

## Overview

This project develops a multimodal regression model that integrates two complementary data sources:

- **Tabular Data**: Property attributes (bedrooms, bathrooms, square footage, location)
- **Satellite Imagery**: Visual neighborhood context (green space, density, accessibility)

The fusion of structured data and visual features enables more accurate property valuation by capturing both measurable characteristics and environmental context.

## Repository Structure

```
.
├── notebook/
│   ├── processed_data/          # Preprocessed datasets and trained models
│   ├── preprocessing.ipynb      # Data cleaning and feature engineering
│   ├── model_training.ipynb     # Multimodal model training pipeline
│   ├── 24410015_final.csv       # Final predictions (id, predicted_price)
│   ├── best_multimodal_model.pth
│   └── best_multimodal_model_finetuned.pth
├── data_fetcher.py              # Mapbox API integration for satellite images
├── main.py                       # CLI entry point for data fetching
├── 24410015_report.pdf          # Comprehensive project report
├── requirements.txt             # Python dependencies
├── .env                         # Environment variables (MAPBOX_TOKEN)
└── README.md
```

## Installation

### Prerequisites

- Python 3.8 or higher
- Mapbox API key (free tier available at https://mapbox.com)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Lakshya44444/CDC_DATASCIENCE_OPEN_PROJECT.git
cd CDC_DATASCIENCE_OPEN_PROJECT
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root with your Mapbox API key:
```
MAPBOX_TOKEN=your_token_here
```

## Usage

### 1. Fetch Satellite Images

Download satellite imagery for training data:
```bash
python main.py path/to/training_data.csv
```

Or directly:
```bash
python data_fetcher.py path/to/training_data.csv
```

Features:
- Automatic API usage tracking (Mapbox Free Tier: 50,000 requests/month)
- Rate limiting with 2,000 request safety buffer
- Resume capability for interrupted downloads
- Skip already downloaded images

### 2. Data Preprocessing

Open and run the preprocessing notebook:
```
notebook/preprocessing.ipynb
```

This notebook handles:
- Data cleaning and validation
- Feature engineering from tabular data
- Data scaling and normalization
- Train/validation/test split

Outputs are saved to `notebook/processed_data/`

### 3. Model Training

Open and run the model training notebook:
```
notebook/model_training.ipynb
```

Includes:
- Multimodal neural network architecture combining CNN and tabular features
- Two-stage training: backbone freezing followed by fine-tuning
- Model evaluation and performance metrics
- Grad-CAM visualization for explainability

Pretrained models are included:
- `best_multimodal_model.pth` - Initial training checkpoint
- `best_multimodal_model_finetuned.pth` - Fine-tuned final model

## Results

The multimodal model was evaluated against a tabular-only baseline:

| Model | R² Score | RMSE | Notes |
|-------|----------|------|-------|
| XGBoost (Tabular Only) | 0.898 | Lower | Baseline using structured features |
| Multimodal Network | 0.884 | Competitive | Incorporates visual neighborhood context |

### Key Insights

Visual features extracted from satellite imagery reveal:
- Green space proximity correlates with higher property values
- Dense urban concrete areas show lower valuations
- Road accessibility and open areas increase property valuation
- Neighborhood composition significantly influences prices

## Project Deliverables

1. **Prediction File**: `notebook/24410015_final.csv`
   - Format: id, predicted_price
   - Test set predictions from the trained model

2. **Code Pipeline**:
   - `data_fetcher.py` - Production-ready image fetching with API management
   - `preprocessing.ipynb` - Reproducible data preparation
   - `model_training.ipynb` - Complete training workflow

3. **Documentation**: `24410015_report.pdf`
   - Architecture diagrams
   - Exploratory data analysis
   - Model performance analysis
   - Visual explainability results

## Technical Stack

- **Data Processing**: pandas, NumPy, GeoPandas
- **Deep Learning**: PyTorch
- **Image Processing**: OpenCV, PIL
- **Machine Learning**: scikit-learn, XGBoost
- **APIs**: Mapbox Static Images API
- **Visualization**: Matplotlib, Seaborn

## Environment Variables

Required in `.env` file:
- `MAPBOX_TOKEN`: Your Mapbox API key for satellite image downloads

## Configuration

Image fetching parameters can be adjusted in `data_fetcher.py`:
- `ZOOM`: Zoom level (default: 18)
- `WIDTH` / `HEIGHT`: Image dimensions (default: 600x600)
- `MAX_ALLOWED_REQUESTS`: Monthly API limit safety threshold

## Notes

- Mapbox free tier provides 50,000 static image requests per month
- Project includes a safety buffer to prevent exceeding API limits
- Usage is tracked in `mapbox_usage_log.json`
- All trained models are included; retraining is optional

## Project Information

**Hackathon**: Rajiv Intra-Bhawan Hackathon 2026  
**Project Name**: Multimodal Real Estate Valuation  
**Submitted by**: Rajiv  
**Objective**: Develop a multimodal regression pipeline that combines tabular housing data with satellite imagery for accurate property valuation.

## License

This project was developed for the Rajiv Intra-Bhawan Hackathon 2026 and is intended for educational and research purposes.

## References

- Dataset: Kaggle House Sales Prediction
- Mapbox Static Images API: https://docs.mapbox.com/api/maps/static-images/
- PyTorch: https://pytorch.org/
