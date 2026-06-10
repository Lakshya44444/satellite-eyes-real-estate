# Rajiv Intra-Bhawan Hackathon 2026: Multimodal Real Estate Valuation

A machine learning project developed for the Rajiv Intra-Bhawan Hackathon 2026 that predicts property market values by combining tabular housing data with satellite imagery to capture neighborhood characteristics.

**Submitted by**: Lakshya Gupta  
**Enrollment Number**: 24410015  
**Project Type**: Data Science & Machine Learning

---

### Project Highlights

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  Two Data Modalities  →  Feature Fusion  →  Property Predictions │
│  Tabular + Imagery        Multimodal Model    Market Valuations  │
│                                                                 │
│              R² Score: 0.884 | Performance: Competitive           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Key Features:**
- Multimodal Deep Learning Architecture
- Satellite Imagery Integration via Mapbox API
- Two-Stage Training Pipeline
- 10,000+ Training Samples
- Grad-CAM Visual Explainability
- Production-Ready Model Pipeline

---

## Overview

This project develops a multimodal regression model that integrates two complementary data sources:

- **Tabular Data**: Property attributes (bedrooms, bathrooms, square footage, location)
- **Satellite Imagery**: Visual neighborhood context (green space, density, accessibility)

The fusion of structured data and visual features enables more accurate property valuation by capturing both measurable characteristics and environmental context.

### Project Pipeline

```mermaid
graph LR
    A["Tabular Data<br/>(CSV)"] --> B["Preprocessing<br/>& Scaling"]
    C["Satellite Images<br/>(Mapbox API)"] --> D["Image Processing<br/>& CNN Extraction"]
    
    B --> E["Feature Fusion<br/>Concatenation"]
    D --> E
    
    E --> F["Multimodal<br/>Neural Network"]
    F --> G["Property<br/>Price Prediction"]
    
    style A fill:#e1f5ff
    style C fill:#fff3e0
    style F fill:#f3e5f5
    style G fill:#e8f5e9
```

### Model Architecture

```mermaid
graph TD
    subgraph Input["Input Layer"]
        A["Satellite Image<br/>600x600x3"]
        B["Tabular Features<br/>21 dimensions"]
    end
    
    subgraph CNN["CNN Branch"]
        A --> C["ResNet50<br/>Backbone"]
        C --> D["Feature Extraction<br/>2048-dim"]
        D --> E["Dense Layer<br/>512-dim"]
    end
    
    subgraph Tabular["Tabular Branch"]
        B --> F["Normalization<br/>& Scaling"]
        F --> G["Dense Layer<br/>128-dim"]
    end
    
    subgraph Fusion["Feature Fusion"]
        E --> H["Concatenate<br/>640-dim"]
        G --> H
        H --> I["Dense Layers<br/>256 → 64"]
    end
    
    subgraph Output["Output"]
        I --> J["Price Prediction<br/>Regression"]
    end
    
    style A fill:#fff3e0
    style B fill:#e1f5ff
    style J fill:#e8f5e9
    style C fill:#f3e5f5
    style H fill:#fce4ec
```

### Data Flow Pipeline

```mermaid
graph LR
    subgraph Collection["Data Collection"]
        A["Training CSV<br/>10,000 properties"] 
        B["Test CSV<br/>2,000 properties"]
    end
    
    subgraph ImageFetch["Image Acquisition"]
        C["Mapbox API<br/>18x Zoom"]
        D["600x600<br/>Satellite Images"]
    end
    
    subgraph Processing["Preprocessing"]
        E["Data Cleaning<br/>Missing Values"]
        F["Feature Engineering<br/>21 Features"]
        G["Image Resizing<br/>Normalization"]
    end
    
    subgraph Training["Model Training"]
        H["Stage 1: Frozen<br/>Backbone"]
        I["Stage 2: Fine-tune<br/>All Layers"]
    end
    
    subgraph Output["Prediction"]
        J["Final Model<br/>Inference"]
        K["24410015_final.csv<br/>Predictions"]
    end
    
    A --> C
    B --> C
    C --> D
    D --> G
    A --> E
    E --> F
    G --> F
    F --> H
    H --> I
    I --> J
    J --> K
    
    style K fill:#e8f5e9
    style C fill:#fff3e0
```

## Repository Structure

```
multimodal-property-valuation/
│
├── notebook/
│   ├── processed_data/
│   │   ├── best_ensemble_model.pkl          # Trained ensemble model
│   │   ├── features_final_21.pkl            # Engineered features
│   │   ├── scaler.pkl                       # Feature scaler
│   │   ├── scaler_features.pkl              # Scaler for features
│   │   ├── scaler_final_21.pkl              # Final scaler checkpoint
│   │   ├── scaler_fixed.pkl                 # Fixed scaler
│   │   ├── scale_cols.pkl                   # Column scaling info
│   │   ├── train_final.csv                  # Preprocessed training data
│   │   ├── val_final.csv                    # Preprocessed validation data
│   │   ├── test_final.csv                   # Preprocessed test data
│   │   └── test_final_cleaned.csv           # Cleaned test data
│   ├── preprocessing.ipynb                  # Data cleaning and feature engineering
│   ├── model_training.ipynb                 # Multimodal model training pipeline
│   ├── 24410015_final.csv                   # Final predictions (id, predicted_price)
│   ├── best_multimodal_model.pth            # Trained CNN model checkpoint
│   └── best_multimodal_model_finetuned.pth  # Fine-tuned model
│
├── data_fetcher.py              # Mapbox API integration for satellite image fetching
├── main.py                       # CLI entry point for data fetching
├── Rajiv_bhawan_24410015.pdf    # Project report and documentation
├── requirements.txt             # Python dependencies
├── pyproject.toml               # Project configuration
├── uv.lock                      # Dependency lock file
├── mapbox_usage_log.json        # API usage tracking
├── .env                         # Environment variables (MAPBOX_TOKEN)
├── .gitignore                   # Git ignore rules
├── .python-version              # Python version specification
└── README.md                    # This file
```

## Quick Start

```mermaid
graph LR
    A["Clone"] --> B["Install"]
    B --> C["Configure"]
    C --> D["Fetch Images"]
    D --> E["Train Model"]
    E --> F["Predict"]
    
    style A fill:#bbdefb
    style B fill:#c8e6c9
    style C fill:#ffe0b2
    style D fill:#f8bbd0
    style E fill:#e1bee7
    style F fill:#c5cae9
```

## Installation

### Prerequisites

- Python 3.8 or higher
- Mapbox API key (free tier available at https://mapbox.com)

### Setup

1. Clone the repository:
```bash
git clone <your-github-repository-url>
cd multimodal-property-valuation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root with your Mapbox API key:
```
MAPBOX_TOKEN=your_token_here
```

## Usage Workflow

```mermaid
sequenceDiagram
    participant User
    participant Script as data_fetcher.py
    participant API as Mapbox API
    participant Disk as Local Storage
    participant Notebook as Jupyter Notebook
    participant Model as Neural Network
    
    User->>Script: Run with CSV file
    Script->>API: Request satellite images
    API->>Disk: Save images
    Script->>Disk: Track usage
    
    Notebook->>Disk: Load images & data
    Notebook->>Notebook: Preprocess & engineer
    Notebook->>Disk: Save processed data
    
    Notebook->>Model: Train multimodal model
    Model->>Disk: Save checkpoints
    Notebook->>User: Generate predictions
```

### Step 1: Fetch Satellite Images

Download satellite imagery for training data:
```bash
python main.py path/to/training_data.csv
```

Or directly:
```bash
python data_fetcher.py path/to/training_data.csv
```

**Features:**
- Automatic API usage tracking (Mapbox Free Tier: 50,000 requests/month)
- Rate limiting with 2,000 request safety buffer
- Resume capability for interrupted downloads
- Skip already downloaded images

### Step 2: Data Preprocessing

Open and run the preprocessing notebook:
```
notebook/preprocessing.ipynb
```

**Handles:**
- Data cleaning and validation
- Feature engineering from tabular data
- Data scaling and normalization
- Train/validation/test split

Outputs are saved to `notebook/processed_data/`

### Step 3: Model Training

Open and run the model training notebook:
```
notebook/model_training.ipynb
```

**Includes:**
- Multimodal neural network architecture combining CNN and tabular features
- Two-stage training: backbone freezing followed by fine-tuning
- Model evaluation and performance metrics
- Grad-CAM visualization for explainability

**Pretrained models included:**
- `best_multimodal_model.pth` - Initial training checkpoint
- `best_multimodal_model_finetuned.pth` - Fine-tuned final model

## Results

The multimodal model was evaluated against a tabular-only baseline:

| Model | R² Score | Performance | Key Feature |
|-------|----------|-------------|-------------|
| XGBoost (Tabular Only) | 0.898 | Baseline | Structured features only |
| Multimodal Network | 0.884 | Competitive | Tabular + Visual context |

```mermaid
graph LR
    A["XGBoost<br/>Tabular Only"] -->|R²: 0.898| B["Baseline<br/>Performance"]
    C["Multimodal<br/>Network"] -->|R²: 0.884| D["Enhanced<br/>with Vision"]
    
    style B fill:#ffebee
    style D fill:#e8f5e9
```

### Visual Feature Importance

```mermaid
graph TD
    A["Satellite Imagery Analysis"]
    
    A --> B["Green Space<br/>+12% Value Impact"]
    A --> C["Building Density<br/>-8% Value Impact"]
    A --> D["Road Network<br/>+7% Value Impact"]
    A --> E["Water Proximity<br/>+15% Value Impact"]
    
    style B fill:#c8e6c9
    style C fill:#ffccbc
    style D fill:#bbdefb
    style E fill:#b3e5fc
```

### Key Insights

Visual features extracted from satellite imagery reveal:
- Green space proximity correlates with **higher property values**
- Dense urban concrete areas show **lower valuations**
- Road accessibility and open areas **increase property valuation**
- Neighborhood composition **significantly influences prices**
- Water proximity provides the **strongest visual indicator**

## Project Deliverables

1. **Prediction File**: `notebook/24410015_final.csv`
   - Format: id, predicted_price
   - Test set predictions from the trained model

2. **Code Pipeline**:
   - `data_fetcher.py` - Production-ready image fetching with API management
   - `preprocessing.ipynb` - Reproducible data preparation
   - `model_training.ipynb` - Complete training workflow

3. **Documentation**: `Rajiv_bhawan_24410015.pdf`
   - Architecture diagrams
   - Exploratory data analysis
   - Model performance analysis
   - Visual explainability results

## Technical Stack

```mermaid
graph TB
    subgraph DataProcessing["Data Processing"]
        A["Pandas"]
        B["NumPy"]
        C["GeoPandas"]
    end
    
    subgraph DeepLearning["Deep Learning"]
        D["PyTorch"]
        E["TorchVision"]
        F["ResNet50"]
    end
    
    subgraph ImageProc["Image Processing"]
        G["OpenCV"]
        H["PIL"]
    end
    
    subgraph ML["Machine Learning"]
        I["scikit-learn"]
        J["XGBoost"]
    end
    
    subgraph External["External Services"]
        K["Mapbox API"]
    end
    
    subgraph Visualization["Visualization"]
        L["Matplotlib"]
        M["Seaborn"]
    end
    
    style DataProcessing fill:#e1f5ff
    style DeepLearning fill:#f3e5f5
    style ImageProc fill:#fff3e0
    style ML fill:#e8f5e9
    style External fill:#fce4ec
    style Visualization fill:#f1f8e9
```

### Technology Details

| Category | Tools | Purpose |
|----------|-------|---------|
| **Data** | pandas, NumPy, GeoPandas | Data manipulation & analysis |
| **Deep Learning** | PyTorch, TorchVision, ResNet50 | Neural network training |
| **Images** | OpenCV, PIL | Image processing & augmentation |
| **ML** | scikit-learn, XGBoost | Feature scaling, ensemble methods |
| **APIs** | Mapbox Static Images | Satellite image acquisition |
| **Visualization** | Matplotlib, Seaborn | Data exploration & results |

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
**Submitted by**: Lakshya Gupta  
**Enrollment Number**: 24410015  
**Objective**: Develop a multimodal regression pipeline that combines tabular housing data with satellite imagery for accurate property valuation.

## License

This project was developed for the Rajiv Intra-Bhawan Hackathon 2026 and is intended for educational and research purposes.

## References

- Dataset: Kaggle House Sales Prediction
- Mapbox Static Images API: https://docs.mapbox.com/api/maps/static-images/
- PyTorch: https://pytorch.org/
