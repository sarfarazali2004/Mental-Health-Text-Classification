# Mental-Health-Text-Classification

## Project Overview

This project focuses on classifying mental health-related text into different categories using Natural Language Processing (NLP) and Deep Learning techniques.

The project explores two approaches:

1. Word2Vec + BiLSTM
2. BERT (Bidirectional Encoder Representations from Transformers)

The objective is to understand how traditional word embeddings and Transformer-based models perform on mental health text classification.

## Problem Statement

Mental health-related text contains valuable linguistic patterns that can help identify different emotional and psychological states.

This project uses NLP and Deep Learning models to classify text into four categories:

- Normal
- Depression
- Suicidal
- Anxiety

## Dataset

Dataset: Mental Health Text Classification Dataset

Training dataset details:

- Total records: 49,612
- Text column: `text`
- Target column: `status`

### Class Distribution

| Category | Number of Records |
|---|---:|
| Normal | 18,391 |
| Depression | 14,506 |
| Suicidal | 11,212 |
| Anxiety | 5,503 |
| **Total** | **49,612** |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras
- Gensim
- Word2Vec
- BERT
- Hugging Face Transformers

## Project Workflow

1. Dataset Loading
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis
4. Text Tokenization
5. Text Vectorization and Embedding
6. Model Building
7. Model Training
8. Model Evaluation
9. Performance Comparison

## Approach 1: Word2Vec + BiLSTM

Word2Vec was used to generate word embeddings that represent words as numerical vectors.

### Architecture

- Word2Vec Embeddings
- Embedding Matrix: 20,001 × 100
- BiLSTM Layer: 64 units
- Dropout: 0.5
- Dense Output Layer: 4 neurons
- Activation: Softmax

The Word2Vec embedding layer was configured as non-trainable.

### Performance

Test Accuracy: **74.8%**

### Class-wise F1 Scores

| Category | F1-Score |
|---|---:|
| Anxiety | 0.77 |
| Depression | 0.66 |
| Normal | 0.81 |
| Suicidal | 0.77 |

## Approach 2: BERT

BERT (Bidirectional Encoder Representations from Transformers) was explored to improve classification performance.

Unlike traditional word embeddings, BERT generates contextualized word representations by considering surrounding words and their context.

This helps the model understand the meaning of words based on how they are used in a sentence.

The BERT implementation achieved better performance than the BiLSTM approach in our experiments.

## Model Comparison

| Model | Approach | Performance |
|---|---|---|
| BiLSTM | Word2Vec Embeddings | 74.8% accuracy |
| BERT | Transformer-based | Better than BiLSTM |

## Key Learnings

- Text preprocessing and NLP techniques.
- Word2Vec word embedding generation.
- Building BiLSTM architectures.
- Understanding contextual embeddings.
- Working with Transformer-based BERT models.
- Comparing traditional deep learning and Transformer approaches.
- Evaluating multi-class classification models.

## Installation and Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd "Mental Health Text Classification"
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run your application or notebook according to the project setup.

## Project Structure

```text
Mental Health Text Classification/
│
├── notebooks/
│   ├── bilstm_model.ipynb
│   └── bert_model.ipynb
│
├── dataset/
│
├── models/
│
├── requirements.txt
├── README.md
└── app.py
```

Update this structure according to your actual repository files.

## Future Improvements

- Improve classification performance through fine-tuning.
- Experiment with advanced Transformer architectures.
- Explore explainable AI techniques.
- Evaluate model generalization on external datasets.
- Develop an interactive text classification application.

## Disclaimer

This project is intended for educational and research purposes only. Its predictions are not clinical diagnoses and should not be used as a substitute for professional mental health assessment or support.

## Author

Machine Learning and Data Science Enthusiast
