# Machine Learning for Bank Marketing

An end-to-end machine learning project that predicts whether a bank client will subscribe to a term deposit using historical marketing campaign data. Logistic Regression and K-Nearest Neighbors (KNN) are implemented from scratch in Python and evaluated on the same held-out test set.

## Project Overview

Direct marketing campaigns require banks to allocate time and resources across potential customers. This project investigates whether customer characteristics, financial information, and campaign history can help identify clients who are more likely to subscribe to a term deposit.

The analysis covers exploratory data analysis, data preprocessing, algorithm implementation, model training, and comparative performance evaluation, with particular attention to class imbalance and the practical limitations of accuracy as an evaluation metric.

## Dataset

The project uses the [Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) from the UCI Machine Learning Repository, supplied in ARFF format.

| Dataset Characteristic | Value |
| --- | ---: |
| Total Observations | 45,211 |
| Original Predictor Variables | 16 |
| Target Variable | Term Deposit Subscription (Yes/No) |
| Non-Subscribers | 88.30% |
| Subscribers | 11.70% |
| Training Observations | 36,168 |
| Testing Observations | 9,043 |
| Features After Preprocessing | 50 |

The predictors include client demographics, account balances, existing loans, contact information, and previous marketing campaign outcomes.

## Methodology

### 1. Exploratory Data Analysis

- Loaded ARFF data using SciPy and converted it into a pandas DataFrame.
- Decoded categorical values, standardized target labels, and inspected data types and missing values.
- Examined the distribution of term deposit subscriptions.
- Analyzed relationships between financial characteristics and subscription outcomes.
- Created bar charts, box plots, correlation matrices, and pair plots.
- Identified a substantial imbalance between subscribers and non-subscribers.

### 2. Data Preprocessing

- Excluded call duration from the predictive features because it is not known before a marketing call concludes, reducing the risk of data leakage.
- Converted subscription outcomes into binary labels (0 = No, 1 = Yes).
- Created a stratified 80/20 training and testing split using a fixed random seed of 42.
- Applied one-hot encoding to categorical features.
- Standardized numerical features using StandardScaler.
- Fitted preprocessing transformations exclusively on the training set before applying them to the test set.
- Combined numerical and categorical features into arrays suitable for model training.
- Added an intercept column for the Logistic Regression model.

### 3. Model Implementation

Both classification algorithms were implemented from scratch using NumPy rather than imported from scikit-learn's model library. Scikit-learn was used for preprocessing, data splitting, and performance evaluation.

#### Logistic Regression

The Logistic Regression model was implemented using:

- Sigmoid activation function
- Binary negative log-likelihood loss
- Mini-batch gradient descent
- Randomized weight initialization
- Iterative parameter optimization
- Binary classification threshold of 0.5
- Training loss tracking and visualization

| Hyperparameter | Value |
| --- | ---: |
| Learning Rate | 0.05 |
| Batch Size | 256 |
| Epochs | 75 |
| Random Seed | 42 |
| Classification Threshold | 0.5 |

#### K-Nearest Neighbors (KNN)

The KNN model was implemented using:

- Euclidean distance calculations
- Distance-based neighbor selection
- Majority voting
- Custom prediction logic

| Hyperparameter | Value |
| --- | --- |
| Number of Neighbors (K) | 15 |
| Distance Metric | Euclidean Distance |
| Classification Method | Majority Voting |

## Model Performance

Both models were evaluated using the same 9,043 held-out test observations to ensure a consistent comparison.

| Evaluation Metric | Logistic Regression | K-Nearest Neighbors |
| --- | ---: | ---: |
| Test Accuracy | 89.22% | 89.21% |
| Subscriber Precision | 0.66 | 0.65 |
| Subscriber Recall | 0.16 | 0.17 |
| Subscriber F1-Score | 0.26 | 0.27 |
| Macro F1-Score | 0.60 | 0.61 |
| Weighted F1-Score | 0.86 | 0.86 |

### Confusion Matrix Comparison

| Classification Outcome | Logistic Regression | K-Nearest Neighbors |
| --- | ---: | ---: |
| True Negatives | 7,896 | 7,887 |
| False Positives | 89 | 98 |
| False Negatives | 886 | 878 |
| True Positives | 172 | 180 |

## Key Findings

- Both models achieved approximately 89.2% classification accuracy.
- A majority-class baseline that always predicts non-subscription achieves approximately 88.3% accuracy.
- Logistic Regression achieved marginally higher overall accuracy and subscriber precision.
- K-Nearest Neighbors correctly identified slightly more subscribers and achieved a marginally higher subscriber F1-score.
- Both models struggled to identify the minority class, missing more than 80% of actual subscribers.
- Accuracy alone was insufficient to determine the effectiveness of either classification model.

The results demonstrate the importance of evaluating machine learning models using multiple performance metrics, particularly when working with imbalanced datasets.

## Business Applications

Predictive modeling can support financial institutions in making more informed direct marketing decisions.

Potential applications include:

- Identifying customers with a higher likelihood of subscribing to financial products.
- Supporting customer segmentation and targeted marketing strategies.
- Improving the allocation of marketing resources.
- Reducing unnecessary customer outreach.
- Evaluating the effectiveness of data-driven campaign strategies.

Although both models provide a foundation for predictive marketing analytics, their relatively low subscriber recall limits their immediate suitability for operational deployment without further refinement.

## Technologies and Technical Skills

| Technology | Application |
| --- | --- |
| Python | Data analysis and machine learning implementation |
| NumPy | Numerical computation and custom algorithm development |
| pandas | Data cleaning, manipulation, and exploration |
| SciPy | ARFF dataset loading |
| Matplotlib | Data visualization and learning curves |
| Seaborn | Statistical visualization and exploratory analysis |
| scikit-learn | Data preprocessing, stratified sampling, and model evaluation |
| Jupyter Notebook | Interactive development and analytical documentation |
| Git / GitHub | Version control and project documentation |

### Technical Concepts Demonstrated

- Supervised Machine Learning
- Binary Classification
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Data Leakage Prevention
- Categorical Data Encoding
- Feature Standardization
- Gradient Descent
- Loss Function Implementation
- Distance-Based Classification
- Imbalanced Data Analysis
- Statistical Model Evaluation
- Business-Oriented Data Interpretation

## Repository Structure

| File | Description |
| --- | --- |
| [3156_Final_Project.ipynb](3156_Final_Project.ipynb) | Complete data analysis, preprocessing, custom model implementations, visualizations, and evaluation results |
| [bank-marketing.arff](bank-marketing.arff) | Original Bank Marketing dataset |
| [3156 Final Project Report.pdf](3156%20Final%20Project%20Report.pdf) | Accompanying project report |
| README.md | Project documentation, methodology, and findings |

## Running the Project

### 1. Clone the Repository

```bash
git clone https://github.com/andrew-garcia-UNCchar/3156-Machine-Learning-for-Bank-Marketing.git

cd 3156-Machine-Learning-for-Bank-Marketing
```

### 2. Install Dependencies

```bash
python -m pip install numpy pandas scipy matplotlib seaborn "scikit-learn>=1.2" notebook
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook 3156_Final_Project.ipynb
```

### 4. Execute the Notebook

Run the notebook cells sequentially to reproduce the exploratory analysis, data preprocessing, model training, and performance evaluation.

The dataset is included in the repository and does not require a separate download.

The custom KNN implementation may require additional execution time because it directly calculates distances between testing observations and training observations.

## Limitations and Future Improvements

### Current Limitations

- Significant class imbalance favors predictions toward the majority class.
- Both models demonstrate relatively low recall for actual subscribers.
- Only two classification algorithms were evaluated.
- Performance was evaluated using a single stratified training and testing split.
- The custom KNN implementation can be computationally expensive for larger datasets.

### Potential Improvements

- Investigate oversampling, undersampling, and class-weighted learning techniques.
- Evaluate alternative classification thresholds to improve minority-class recall.
- Implement additional classification algorithms, including Decision Trees, Random Forests, and Gradient Boosting.
- Introduce stratified cross-validation and systematic hyperparameter tuning.
- Incorporate precision-recall curves and average precision into model evaluation.
- Evaluate the financial implications of false-positive and false-negative predictions.
- Verify that all predictive features are available at the intended campaign decision point before considering deployment.

These improvements represent potential extensions of the project rather than features of the current implementation.

## Lessons Learned

This project demonstrates the complete supervised machine learning workflow, from raw data collection and preparation to model implementation and performance evaluation.

Implementing Logistic Regression and K-Nearest Neighbors from scratch provided practical experience with the mathematical foundations of machine learning, including gradient descent, loss functions, distance calculations, and classification logic.

The project also reinforced the importance of preventing data leakage, recognizing class imbalance, and selecting evaluation metrics that align with real-world business objectives rather than relying exclusively on overall accuracy.

## Author

**Andrew Garcia**

University of North Carolina at Charlotte

B.S. in Computer Science — Data Science Concentration

ITCS 3156 — Introduction to Machine Learning

## Dataset Reference

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository.

- [Dataset Source](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- [Dataset DOI](https://doi.org/10.24432/C5K306)
