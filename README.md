# Insurance Charges Prediction

## Overview

This project focuses on predicting medical insurance charges using different machine learning algorithms. The main goal is to explore how different regression techniques perform on insurance data and understand how factors such as age, BMI, smoking status, and other personal characteristics relate to medical expenses.

I implemented five models: Linear Regression, Ridge Regression, Lasso Regression, Elastic Net, and Naive Bayes. I also generated graphs for the regression models to visualize their results and better understand their behavior.

The project was developed using Python and Scikit-learn as a practical exercise in machine learning, data analysis, and model evaluation.

## Models Implemented

**Linear Regression**

Used as the baseline model to estimate medical insurance charges based on the available features.

**Ridge Regression**

Applies L2 regularization to control the size of model coefficients and help reduce overfitting.

**Lasso Regression**

Uses L1 regularization, which can reduce some coefficients to zero and help identify less influential features.

**Elastic Net Regression**

Combines L1 and L2 regularization. It provides another approach to handling model complexity and feature selection.

**Naive Bayes**

Included to explore probabilistic classification. Since insurance charges are continuous values, they need to be grouped into categories if the implementation uses a standard Naive Bayes classifier.

## Dataset

The project uses `insurance.csv`, which contains information about individuals and their medical insurance costs.

The dataset includes the following commonly used features:

- `age` : Age of the individual
- `sex` : Gender
- `bmi` :Body Mass Index
- `children` : Number of dependent children
- `smoker` : Smoking status
- `region` : Residential region
- `charges` : Medical insurance charges

The `charges` column is the target variable for the regression models.

## Visualizations

The regression graphs are stored in the `OutGraphs` directory. They provide a visual reference for reviewing the outputs of the different models.

### Linear Regression
![Linear Regression](OutGraphs/linear_rig.png)

### Ridge Regression
![Ridge Regression](OutGraphs/Ridge_rig.png)

### Lasso Regression
![Lasso Regression](OutGraphs/Lasso_rig.png)

### Elastic Net Regression
![Elastic Net Regression](OutGraphs/elasticnet_reg.png)

These graphs are included to make the model outputs easier to inspect and compare. Their specific interpretation depends on the variables and results plotted in each figure.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Structure

```text
Insurance-Charges-Prediction/
│
├── OutGraphs/
│   ├── Lasso_rig.png
│   ├── Ridge_rig.png
│   ├── elasticnet_reg.png
│   └── linear_rig.png
│
├── README.md
├── elasticnet.py
├── insurance.csv
├── lasso.py
├── linear.py
├── naiveB.py
├── requirements.txt
└── ridge.py
```

## Getting Started

### 1. Clone the repository

```bash
git clone YOUR-REPOSITORY-URL
cd Insurance-Charges-Prediction
```

Replace `YOUR-REPOSITORY-URL` with the actual URL of your GitHub repository.

### 2. Install the dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the models

Each model can be run separately:

```bash
python linear.py
python ridge.py
python lasso.py
python elasticnet.py
python naiveB.py
```

The scripts use the dataset and generate results according to their individual implementations.

## Model Evaluation

The regression models can be compared using Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and the R² score.

These metrics help assess prediction errors and how well the models explain variations in insurance charges. If Naive Bayes is used for classifying charge categories, classification metrics such as accuracy, precision, recall, and F1-score are more appropriate.

## Purpose of the Project

This project provided an opportunity to work with multiple machine learning algorithms on the same dataset and explore the differences between ordinary regression and regularized regression. It also demonstrates the importance of data preprocessing, visualization, and appropriate model evaluation.

The results should be interpreted in the context of the dataset and the methods used. The project is intended for learning and experimentation, not for making actual insurance pricing decisions.

## Author

**Md. Sani-Ul Islam**  
