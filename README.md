# TruthSift: Fake News Detection with Machine Learning and Deep Learning

TruthSift is an end-to-end fake-news detection project built on the WELFake dataset. It compares classical machine-learning methods with neural-network architectures and introduces an optimized bidirectional LSTM model for binary news classification.

The repository includes the complete experimental notebook, saved evaluation metrics, and an interactive Dash dashboard for exploring and comparing model performance.

## Key Features

- Exploratory data analysis of news labels, article lengths, and title lengths
- Text cleaning and preprocessing with Porter stemming
- Combined title and article-content features
- Reproducible stratified training and validation split
- Classical baselines using Support Vector Machine and Random Forest
- Deep-learning baselines using SimpleNN, RNN, LSTM, and CNN
- Optimized Bi-LSTM model with pretrained GloVe word embeddings
- Evaluation using accuracy, precision, recall, F1-score, confusion matrices, ROC curves, and precision-recall curves
- Interactive dashboard for side-by-side model comparison

## Dataset

The project uses the **WELFake dataset**, which contains news titles, article text, and a binary label:

- `0` — real news
- `1` — fake news

Download the dataset separately and place it in the project root with the following filename:

```text
WELFake_Dataset.csv
```

The dataset is intentionally excluded from version control because of its size. The notebook can save a processed copy as `WELFake_preprocessed.csv` so the preprocessing stage does not need to be repeated on every run.

## Processing and Training Workflow

```text
WELFake dataset
       |
       v
Exploratory data analysis
       |
       v
Missing-value handling and duplicate removal
       |
       v
Title and article-text combination
       |
       v
Language detection and NLP preprocessing
       |
       v
Train/validation split
       |
       +--> SVM / Random Forest
       |
       +--> SimpleNN / RNN / LSTM / CNN
       |
       +--> Optimized Bi-LSTM with GloVe
       |
       v
Evaluation, comparison, and dashboard export
```

## Models

| Model | Category | Main representation |
|---|---|---|
| Random Forest | Classical ML | TF-IDF features |
| Support Vector Machine | Classical ML | TF-IDF features |
| SimpleNN | Deep learning | Learned word embeddings |
| RNN | Deep learning | Sequential word embeddings |
| LSTM | Deep learning | Word2Vec-initialized embeddings |
| CNN | Deep learning | Convolutional text features |
| TruthSift Bi-LSTM | Deep learning | GloVe embeddings and bidirectional LSTM layers |

## Results

The final notebook run produced the following validation results:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| **TruthSift Bi-LSTM** | **0.9785** | **0.9850** | 0.9656 | **0.9752** |
| LSTM | 0.9779 | 0.9805 | 0.9686 | 0.9745 |
| CNN | 0.9775 | 0.9776 | **0.9709** | 0.9742 |
| SVM | 0.9698 | 0.9642 | 0.9668 | 0.9655 |
| SimpleNN | 0.9646 | 0.9645 | 0.9543 | 0.9594 |
| Random Forest | 0.9494 | 0.9415 | 0.9430 | 0.9422 |
| RNN | 0.9428 | 0.9492 | 0.9184 | 0.9336 |

The optimized Bi-LSTM achieved the highest accuracy, precision, and F1-score in this run. Results can vary slightly when models are retrained because of environment, hardware, and library-version differences.

## Repository Structure

```text
.
|-- Code.ipynb             # Complete analysis, training, and evaluation workflow
|-- dashboard.py           # Interactive Dash results dashboard
|-- dashboard_data.pkl     # Precomputed metrics consumed by the dashboard
|-- requirements.txt       # Python dependencies
|-- README.md              # Project documentation
`-- .gitignore             # Excluded datasets, models, caches, and reference files
```

## Installation

Python 3.10 or 3.11 is recommended for compatibility with the machine-learning and deep-learning dependencies.

1. Clone the repository and enter the project directory:

   ```bash
   git clone <repository-url>
   cd <repository-directory>
   ```

2. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate the environment.

   Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   Linux or macOS:

   ```bash
   source .venv/bin/activate
   ```

4. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Download the required NLTK resources if they are not already installed:

   ```python
   import nltk

   nltk.download("punkt")
   nltk.download("stopwords")
   nltk.download("wordnet")
   ```

## Running the Notebook

1. Place `WELFake_Dataset.csv` in the project root.
2. Start Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

3. Open `Code.ipynb` and run the cells in order.

Some stages are computationally expensive. Language detection can take several minutes, and deep-learning training time depends heavily on the available CPU or GPU. After the first preprocessing run, use `WELFake_preprocessed.csv` to skip repeated text processing.

The optimized Bi-LSTM section uses the GloVe `glove.6B.100d.txt` embedding file. The notebook includes a download/preparation step and stores the extracted embeddings under the ignored `glove/` directory.

## Running the Dashboard

The repository already includes `dashboard_data.pkl`, so the dashboard can be viewed without retraining the models:

```bash
python dashboard.py
```

Open the following address in a browser:

```text
http://127.0.0.1:8050
```

The dashboard provides:

- headline performance metrics
- a sortable model-comparison table
- confusion matrices
- ROC and precision-recall visualizations when prediction scores are available
- training curves when model history is available
- comparison of reproduced and reference metrics

To refresh the dashboard with results from a new training run, execute the dashboard-data export cell near the end of `Code.ipynb` before restarting `dashboard.py`.

## Evaluation Metrics

- **Accuracy** measures the proportion of all predictions that are correct.
- **Precision** measures how often articles predicted as fake are actually fake.
- **Recall** measures how many fake articles the model successfully detects.
- **F1-score** balances precision and recall and is the primary ranking metric used in the final comparison.

## Reproducibility Notes

- Random seeds are set in the notebook where supported.
- The train/validation split is stratified to preserve label proportions.
- Large datasets, downloaded embeddings, generated model files, and local environments are excluded through `.gitignore`.
- `dashboard_data.pkl` stores compact, precomputed metrics rather than trained models or the original dataset.

## Technology Stack

- Python, Jupyter Notebook, NumPy, and pandas
- scikit-learn for classical models and evaluation
- TensorFlow/Keras for neural networks
- Gensim and GloVe for word embeddings
- NLTK and langdetect for text processing
- Matplotlib, Seaborn, and Plotly for visualization
- Dash and Dash Bootstrap Components for the interactive dashboard

## Disclaimer

TruthSift is an academic machine-learning project. Its predictions should not be treated as definitive fact-checking decisions; real-world verification should also consider source credibility, context, evidence, and human review.
