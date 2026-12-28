# HOUSE PRICE PREDICTION USING LINEAR REGRESSION

### Oasis Infobyte – Data Analytics Internship
**Level 2 | Task 1: Predicting House Prices with Linear Regression**

**Project Domain:** Data Analytics and Machine Learning  
**Programming Language:** Python  
**Dataset:** Housing.csv  
**Development Environment:** Jupyter Notebook / Google Colab

---

# 1. INTRODUCTION

The real estate sector is an important component of economic activity, where property prices are influenced by several structural and location-related characteristics. The valuation of residential properties depends on factors such as the total area of the house, number of bedrooms, bathrooms, number of floors, availability of parking facilities, furnishing conditions and other property amenities. Understanding the relationship between these characteristics and house prices is important for analysing housing market behaviour and supporting data-driven property valuation.

The present project, titled **House Price Prediction Using Linear Regression**, focuses on analysing residential property data and developing a predictive model using Python. The study applies statistical and machine learning techniques to examine how different housing characteristics are associated with selling prices. The Linear Regression algorithm is used to establish a mathematical relationship between the dependent variable, house price, and a set of independent variables representing property characteristics.

The project begins with the examination of the available housing dataset, followed by data inspection, data cleaning and exploratory data analysis. Different graphical techniques are employed to understand the distribution of house prices and the relationships between selected variables. Categorical variables are converted into numerical representations to make them suitable for machine learning. The processed dataset is subsequently divided into training and testing samples, after which a Linear Regression model is developed and trained. Finally, the model's predictive performance is examined through statistical evaluation measures, graphical comparisons and residual analysis.

The overall purpose is to demonstrate how data analytics and machine learning can be used to transform raw housing information into meaningful analytical insights and price predictions.

# 2. OBJECTIVES OF THE STUDY

The primary objective of this project is to develop a Linear Regression model capable of estimating residential property prices using available housing characteristics. The analysis aims to understand the contribution of different property-related variables to variations in selling prices and to examine whether a linear statistical model can provide a useful approximation of housing prices.

The study also focuses on developing practical skills in Python-based data analysis, beginning with importing and inspecting a dataset and progressing towards data preprocessing, exploratory visualisation, model construction and performance evaluation. Particular attention is given to understanding the distinction between numerical and categorical variables, since both types of information are present in the housing dataset. The project further examines the relationship between actual and predicted prices to understand the predictive behaviour and limitations of the developed model.

# 3. DATASET DESCRIPTION

The project uses the Housing Price Prediction dataset stored in a CSV file named `Housing.csv`. The dataset contains 545 observations and 13 variables, representing different characteristics of residential properties and their corresponding selling prices. It includes both numerical and categorical information, making it appropriate for practising data preprocessing and regression-based machine learning.

The variable `price` represents the selling price of a property and is treated as the dependent variable in the analysis. The remaining twelve variables are considered independent variables because they provide information that may help explain variations in property prices. Numerical variables include area, bedrooms, bathrooms, stories and parking. Categorical variables include mainroad, guestroom, basement, hotwaterheating, airconditioning, prefarea and furnishingstatus.

The area variable represents the size of the property, while bedrooms and bathrooms indicate the internal residential facilities. Stories describe the number of floors, and parking represents the availability of parking spaces. The categorical variables provide information about property facilities and characteristics, including access to the main road, guestroom availability, basement facilities, hot water heating, air conditioning, preferred area classification and furnishing condition.

The target variable is `price`, while the other twelve variables are used as predictors. The dataset therefore provides a structured foundation for examining the relationship between property characteristics and house prices through regression analysis.

# 4. SOFTWARE, PROGRAMMING LANGUAGE AND LIBRARIES

Python is used as the primary programming language because it provides a flexible environment for data manipulation, statistical analysis, visualisation and machine learning. The project can be implemented using either Jupyter Notebook or Google Colab, both of which support interactive execution of Python code and presentation of analytical results.

The Pandas library is used to load, inspect and manipulate the housing dataset, while NumPy supports numerical operations and calculations. Matplotlib and Seaborn are used to create graphical representations that help identify patterns and relationships within the data. Scikit-learn provides the machine learning functions required for dividing the dataset, implementing Linear Regression and evaluating the model's predictive performance.

The following code imports the libraries required throughout the project.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
```

# 5. DATA LOADING AND INITIAL INSPECTION

The first stage of the empirical analysis involves importing the housing dataset into the Python environment. The CSV file is loaded using the Pandas `read_csv()` function, which converts the tabular information into a DataFrame. A DataFrame provides a convenient structure for examining observations, selecting variables and performing subsequent analytical operations.

The initial inspection is important because it provides an overview of the available information before any modifications are made to the dataset. The first five observations are displayed to understand the structure of the records and the format in which numerical and categorical values are stored.

```python
df = pd.read_csv("Housing.csv")

print("Dataset Loaded Successfully")

print(df.head())
```

The dimensions of the dataset are examined using the `shape` attribute, which returns the total number of rows and columns. The column names are displayed to identify the variables included in the analysis. The `info()` function provides information about data types and non-null observations, while `describe()` generates descriptive statistics for numerical variables.

```python
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nDescriptive Statistics:")
print(df.describe())
```

These operations help establish an understanding of the dataset's structure, numerical characteristics and data types. They also provide an initial indication of whether further cleaning or preprocessing may be necessary.

# 6. DATA CLEANING AND PREPROCESSING

Data cleaning is an essential stage of the analysis because the reliability of a predictive model depends partly on the quality of the information supplied to it. Raw datasets may contain missing observations, duplicate records or inconsistencies that can affect the analytical process. Therefore, the housing dataset is examined for missing values and duplicate observations before model development.

The `isnull().sum()` function identifies the number of missing observations in each column. The `duplicated().sum()` function calculates the number of repeated records. If duplicate observations are present, they are removed using the `drop_duplicates()` function.

```python
print("Missing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nDataset Shape After Removing Duplicates:")
print(df.shape)
```

This procedure ensures that duplicate records do not unnecessarily influence the analysis. Missing values are checked separately so that an appropriate treatment can be selected if they are found. The project does not assume that missing values exist or that the dataset is completely free from them without examining the actual output.

# 7. EXPLORATORY DATA ANALYSIS

Exploratory Data Analysis, commonly known as EDA, is performed to understand the characteristics of the dataset and identify patterns that may be relevant to house price prediction. This stage uses descriptive statistics and graphical techniques to examine the distribution of variables and the relationships between property characteristics and selling prices.

The distribution of house prices is examined first because price is the dependent variable of the study. A histogram provides information about the frequency distribution of property prices, while the kernel density estimate gives a smoothed representation of the distribution. This helps identify whether house prices are concentrated within particular ranges or whether the distribution contains substantial asymmetry.

<img width="686" height="470" alt="image" src="https://github.com/user-attachments/assets/4ba0cc3d-f7c1-4d0f-9bd8-64be60c39aa9" />

```python
plt.figure(figsize=(8, 5))

sns.histplot(df["price"], kde=True)

plt.title("Distribution of House Prices")
plt.xlabel("House Price")
plt.ylabel("Frequency")

plt.show()
```

The relationship between property area and house price is subsequently examined using a scatter plot. Area is an important numerical characteristic because the size of a property may be associated with its selling price. The scatter plot provides a visual representation of the relationship between these two variables and helps identify whether larger properties generally tend to have higher prices.

<img width="691" height="470" alt="image" src="https://github.com/user-attachments/assets/a1b6ba1c-e09c-4312-aae6-d1352971a723" />

```python
plt.figure(figsize=(8, 5))

sns.scatterplot(
    x=df["area"],
    y=df["price"]
)

plt.title("Relationship Between Area and House Price")
plt.xlabel("Property Area")
plt.ylabel("House Price")

plt.show()
```

The analysis also examines differences in average property prices across furnishing categories. The furnishingstatus variable classifies properties into furnished, semi-furnished and unfurnished categories. A bar plot is used to compare the average selling prices across these groups, providing an initial understanding of how furnishing conditions are associated with property valuations.

<img width="678" height="470" alt="image" src="https://github.com/user-attachments/assets/a6c021c7-7683-41ff-9d2e-98e128d3a391" />

```python
plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="furnishingstatus",
    y="price"
)

plt.title("Average House Price by Furnishing Status")
plt.xlabel("Furnishing Status")
plt.ylabel("Average House Price")

plt.show()
```

The correlation between numerical variables is examined through a correlation heatmap. Correlation coefficients provide a numerical indication of the direction and strength of linear association between pairs of numerical variables. Positive coefficients indicate that two variables tend to move in the same direction, whereas negative coefficients indicate an inverse relationship. The heatmap uses colour intensity and numerical annotations to make these relationships easier to interpret.

<img width="896" height="682" alt="image" src="https://github.com/user-attachments/assets/fa828678-11ff-4095-a2cb-cc7614f26adc" />

```python
plt.figure(figsize=(12, 8))

numeric_df = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Numerical Variables")

plt.show()
```

The exploratory analysis provides a foundation for understanding the housing data before applying the predictive model. It helps identify the variables that deserve closer attention and provides a visual context for interpreting the results of the regression analysis.

# 8. CATEGORICAL VARIABLE ENCODING

The housing dataset contains both numerical and categorical variables. Numerical variables can be directly supplied to a regression model, but categorical variables require conversion into numerical form. For example, the variables mainroad, guestroom, basement, hotwaterheating and airconditioning contain categories such as yes and no. The furnishingstatus variable contains different furnishing classifications.

To make these variables suitable for the Linear Regression algorithm, One-Hot Encoding is applied using the Pandas `get_dummies()` function. This procedure creates numerical indicator columns representing the available categories. The `drop_first=True` argument removes one category from each encoded categorical variable to avoid redundant dummy variables in the regression design matrix.

The dependent variable is separated from the independent variables before encoding. The `price` column is stored in `y`, while the remaining predictor variables are stored in `X`.

```python
X = df.drop("price", axis=1)

y = df["price"]

X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

print("Encoded Independent Variables:")
print(X.head())

print("\nNumber of Predictors After Encoding:")
print(X.shape[1])
```

After this transformation, the predictor dataset contains numerical values that can be processed by the regression model. This step is particularly important because machine learning algorithms require a suitable numerical representation of the input information.

# 9. TRAINING AND TESTING DATA DIVISION

The dataset is divided into training and testing samples to evaluate the predictive performance of the model using observations that were not used during model estimation. The training sample is used to estimate the relationship between the independent variables and house prices, while the testing sample is reserved for evaluating the model's predictions.

An 80:20 division is applied, where 80 percent of the observations are allocated to the training dataset and the remaining 20 percent are allocated to the testing dataset. The `train_test_split()` function from Scikit-learn performs this division. The `random_state=42` argument ensures that the same division can be reproduced when the code is executed again.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Features:", X_train.shape)

print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)

print("Testing Target:", y_test.shape)
```

This division enables the project to examine whether the developed model can generate useful predictions beyond the observations used for training. It also helps reduce the risk of evaluating the model only on the data from which it learned.

# 10. DEVELOPMENT OF THE LINEAR REGRESSION MODEL

Linear Regression is a supervised machine learning algorithm used to examine the relationship between a dependent variable and one or more independent variables. In this project, the dependent variable is the selling price of the house, while the independent variables represent the physical characteristics and facilities of the property.

The general mathematical representation of a multiple linear regression model is:

**Price = β₀ + β₁X₁ + β₂X₂ + ... + βₖXₖ + ε**

Here, Price represents the dependent variable, β₀ represents the intercept, β₁ to βₖ represent the regression coefficients, X₁ to Xₖ represent the independent variables and ε represents the error term.

The regression coefficients describe the estimated change in the predicted house price associated with a one-unit change in an individual predictor, holding the other model predictors constant. The model estimates these coefficients using the training observations.

The Linear Regression algorithm is implemented through Scikit-learn. The `LinearRegression()` function creates the model, while the `fit()` method estimates the regression parameters using the training data.

```python
model = LinearRegression()

model.fit(X_train, y_train)

print("Linear Regression Model Trained Successfully!")
```

Once the model has been trained, it establishes an estimated relationship between the property characteristics and the corresponding selling prices. The estimated relationship is subsequently used to generate predictions for the testing observations.

# 11. HOUSE PRICE PREDICTION

After completing model training, the testing dataset is supplied to the model to generate predicted house prices. The `predict()` function applies the estimated regression relationship to the independent variables in the testing sample.

The predicted values are stored in the variable `y_pred`. These values are compared with the actual house prices stored in `y_test` to examine the differences between observed and estimated prices.

```python
y_pred = model.predict(X_test)

print("Actual House Prices:")
print(y_test.head())

print("\nPredicted House Prices:")
print(y_pred[:5])
```

The comparison between actual and predicted values provides the basis for evaluating the predictive performance of the model. Smaller differences between the actual and predicted prices generally indicate better predictive performance, although the overall quality of the model must be examined using appropriate statistical measures and diagnostic plots.

# 12. MODEL PERFORMANCE EVALUATION

The performance of the Linear Regression model is evaluated using four statistical measures: Mean Squared Error, Root Mean Squared Error, Mean Absolute Error and the R-squared score. These measures provide different perspectives on the differences between actual and predicted house prices.

Mean Squared Error calculates the average of squared prediction errors. Squaring the errors gives greater weight to larger deviations between actual and predicted prices. Root Mean Squared Error is obtained by taking the square root of the Mean Squared Error and expresses prediction error in the same units as the dependent variable.

Mean Absolute Error measures the average absolute difference between actual and predicted prices. Unlike Mean Squared Error, it does not square the individual errors, making it relatively easier to interpret in the original price units. The R-squared score measures the proportion of variation in the dependent variable explained by the fitted regression model relative to a baseline that predicts the mean of the target variable.

The following code calculates all four evaluation measures.

```python
mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("MODEL PERFORMANCE EVALUATION")

print("--------------------------------")

print("Mean Squared Error:", mse)

print("Root Mean Squared Error:", rmse)

print("Mean Absolute Error:", mae)

print("R-Squared Score:", r2)
```

The evaluation results are interpreted after executing the notebook. A lower MSE, RMSE and MAE generally indicate smaller prediction errors, while a higher R-squared value indicates that a greater proportion of the observed variation in house prices is explained by the fitted model. The R-squared value should not be interpreted as the percentage of predictions that are correct.

# 13. ACTUAL VERSUS PREDICTED PRICE ANALYSIS

A graphical comparison of actual and predicted house prices is performed to examine how closely the model's estimates correspond to the observed values. A scatter plot is created with actual prices on the horizontal axis and predicted prices on the vertical axis.
<img width="678" height="547" alt="image" src="https://github.com/user-attachments/assets/3488bc0e-f993-4ec3-b0e1-59bcfd5d625b" />
If the predictions closely match the actual prices, the plotted observations should generally lie near the 45-degree reference line. Large deviations from this line indicate differences between actual and estimated prices. This visualisation provides an intuitive understanding of the model's predictive behaviour across the testing observations.

```python
plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.7
)

minimum = min(y_test.min(), y_pred.min())

maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual House Prices")

plt.ylabel("Predicted House Prices")

plt.title("Actual vs Predicted House Prices")

plt.show()
```

The reference line represents perfect agreement between actual and predicted prices. The distribution of points around this line helps assess whether the model systematically overestimates or underestimates certain observations.

# 14. RESIDUAL ANALYSIS

Residual analysis is performed to examine the prediction errors generated by the regression model. A residual represents the difference between the actual value and the corresponding predicted value. In this project, residuals are calculated by subtracting predicted house prices from actual house prices.

The distribution of residuals is examined through a histogram with a kernel density estimate. This graphical representation helps understand the concentration and spread of prediction errors. A residual distribution centred around zero is generally desirable, although the distribution should be interpreted alongside other regression diagnostics.

<img width="686" height="470" alt="image" src="https://github.com/user-attachments/assets/15ec5e8c-36f0-486b-9783-3c48ac0579a8" />

```python
residuals = y_test - y_pred

plt.figure(figsize=(8, 5))

sns.histplot(
    residuals,
    kde=True
)

plt.title("Distribution of Residuals")

plt.xlabel("Residual Values")

plt.ylabel("Frequency")

plt.show()
```

A second diagnostic graph examines residuals against predicted house prices. This helps identify possible systematic patterns in prediction errors. If the residuals show a visible pattern or changing spread, it may indicate that the linear specification does not adequately capture all the relationships in the data.

<img width="689" height="470" alt="image" src="https://github.com/user-attachments/assets/b4ab7073-375b-4087-9c0a-5732af49047c" />

```python
plt.figure(figsize=(8, 5))

plt.scatter(
    y_pred,
    residuals,
    alpha=0.7
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted House Prices")

plt.ylabel("Residuals")

plt.title("Residuals vs Predicted House Prices")

plt.show()
```

The residual plot provides an additional diagnostic perspective on the model. A random distribution of residuals around zero is generally consistent with a well-specified linear relationship, while systematic patterns may suggest non-linearity, unequal error variance or other model limitations.

# 15. REGRESSION COEFFICIENT ANALYSIS

Regression coefficient analysis is conducted to examine the estimated relationship between individual predictor variables and house prices. Each coefficient represents the estimated change in the predicted selling price associated with a one-unit change in the corresponding predictor, keeping the other predictors constant.

For numerical variables, the interpretation depends on the unit of measurement. For encoded categorical variables, the coefficient represents the estimated difference relative to the omitted reference category, holding the other predictors constant.

<img width="989" height="590" alt="image" src="https://github.com/user-attachments/assets/0b48464d-6a93-4dbb-b3b8-2f77596e94a2" />

The regression coefficients are extracted from the trained model and organised into a DataFrame for interpretation.

```python
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

coefficients = coefficients.sort_values(
    by="Coefficient",
    ascending=False
)

print(coefficients)
```

The coefficients can also be visualised using a bar chart. This provides a graphical comparison of the direction and magnitude of the estimated coefficients. Since the predictor variables are measured on different scales, coefficient magnitudes should not automatically be treated as a direct ranking of variable importance.

<img width="678" height="547" alt="image" src="https://github.com/user-attachments/assets/20490cef-5e09-4457-93af-8c890cea910a" />

```python
plt.figure(figsize=(10, 7))

sns.barplot(
    data=coefficients,
    x="Coefficient",
    y="Feature"
)

plt.title("Linear Regression Feature Coefficients")

plt.xlabel("Estimated Coefficient")

plt.ylabel("Predictor Variables")

plt.tight_layout()

plt.show()
```

This analysis helps explain how the model represents the relationship between housing characteristics and predicted prices. It also provides an opportunity to connect the statistical output with the economic and practical interpretation of property valuation.

# 16. EXPORTING THE PREDICTION RESULTS

After generating the predictions, the actual prices, predicted prices and residuals are organised into a separate DataFrame. This makes it possible to examine individual prediction errors and retain the model output for documentation and further analysis.

The results are exported as a CSV file named `House_Price_Predictions.csv`. The file can subsequently be opened using spreadsheet software such as Microsoft Excel.

```python
results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

results["Residual"] = (
    results["Actual Price"] -
    results["Predicted Price"]
)

results.to_csv(
    "House_Price_Predictions.csv",
    index=False
)

print("Prediction Results Exported Successfully!")
```

The exported file provides a record of the model's predictions and makes it easier to review the differences between actual and estimated house prices outside the notebook environment.

# 17. PROJECT VISUALISATIONS

The project uses graphical analysis to communicate the characteristics of the housing dataset and the behaviour of the predictive model. The house price distribution histogram provides information about the frequency distribution of selling prices, while the area-versus-price scatter plot examines the relationship between property size and selling price. The furnishing-status bar chart compares average prices across furnishing classifications, and the correlation heatmap displays the linear associations among numerical variables.

The actual-versus-predicted scatter plot provides a direct comparison between observed and estimated prices, while the residual histogram and residual-versus-predicted plot are used to examine the distribution and patterns of prediction errors. The coefficient chart provides an additional interpretation of the estimated regression relationship.

These visualisations complement the numerical evaluation measures and make the analytical findings easier to understand and communicate.

# 18. EXPECTED ANALYTICAL OUTPUT

After executing the complete notebook, the project produces a set of analytical outputs that describe the dataset, the estimated regression model and its predictive performance. These outputs include the initial dataset overview, descriptive statistics, missing-value and duplicate checks, exploratory data visualisations, encoded predictor variables, training and testing sample dimensions, predicted house prices, regression evaluation measures and coefficient estimates.

The project also generates diagnostic visualisations that help examine the relationship between actual and predicted prices and the distribution of residuals. The prediction results are saved separately in a CSV file for further examination.

The actual numerical results are intentionally not specified in this documentation because they must be obtained by executing the model on the dataset. The interpretation of the findings should be based on the output produced by the completed notebook.

# 19. CONCLUSION

The project demonstrates the application of Python-based data analytics and supervised machine learning in the analysis and prediction of residential property prices. By using a housing dataset containing 545 observations and 13 variables, the study examines how property characteristics can be incorporated into a multiple Linear Regression framework to estimate selling prices.

The analytical process begins with data loading and inspection, followed by data cleaning and exploratory visualisation. Numerical and categorical variables are examined, and categorical information is converted into numerical representations using One-Hot Encoding. The processed observations are divided into training and testing samples, allowing the regression model to be estimated on one part of the dataset and evaluated on the remaining observations.

The model's performance is assessed through Mean Squared Error, Root Mean Squared Error, Mean Absolute Error and the R-squared score. Actual-versus-predicted comparisons and residual diagnostics provide additional information about the differences between observed and estimated prices. The coefficient analysis further helps interpret the estimated associations between housing characteristics and predicted selling prices.

Overall, this project provides practical exposure to the complete process of a supervised machine learning exercise, from raw data inspection to model evaluation and interpretation. It also demonstrates how statistical modelling and programming tools can support quantitative analysis in the real estate sector.

# 20. LIMITATIONS OF THE STUDY

The predictive performance of the model depends on the variables available in the dataset and the assumptions underlying the Linear Regression approach. The dataset does not provide every possible characteristic that may influence residential property prices, such as detailed geographical location, neighbourhood-level information, property age and several other market conditions.

Linear Regression also assumes a linear relationship between the predictors and the expected outcome, conditional on the model specification. If important relationships are non-linear or if relevant variables are omitted, prediction errors may remain. The model's estimated coefficients should therefore be interpreted as conditional statistical associations rather than proof of causal relationships.

The dataset represents a particular housing-market context and should not automatically be treated as representative of every geographical housing market. Consequently, the model should be evaluated within the context of the dataset from which it was developed.

# 21. LEARNING OUTCOMES

The completion of this project provides practical experience in handling structured datasets using Python and applying statistical and machine learning methods to a real-world analytical problem. It develops familiarity with data inspection, data cleaning, exploratory data analysis, numerical and categorical variable handling, One-Hot Encoding, training and testing sample construction, Linear Regression estimation and model performance evaluation.

The project also strengthens the ability to interpret statistical outputs, examine regression coefficients, analyse prediction errors and communicate findings through graphical representations. In addition, documenting the project on GitHub provides experience in organising analytical files and presenting a reproducible data analysis workflow.

# 22. PROJECT FOLDER STRUCTURE

The project files are organised in the following structure to maintain clarity and make the repository easy to navigate.

```text
DataAnalytics-L2-HousePricePrediction/
│
├── Housing.csv
│
├── House_Price_Prediction.ipynb
│
├── House_Price_Predictions.csv
│
├── README.md
│
└── Screenshots/
    ├── Dataset_Overview.png
    ├── House_Price_Distribution.png
    ├── Area_vs_House_Price.png
    ├── Correlation_Heatmap.png
    ├── Actual_vs_Predicted.png
    └── Residual_Analysis.png
```

# 23. PROJECT ACKNOWLEDGEMENT

This project has been developed as part of the Oasis Infobyte Data Analytics Internship under Level 2, Task 1. The work provided an opportunity to apply Python programming, exploratory data analysis, statistical modelling and machine learning techniques to a housing price prediction problem.

**Project Title:** House Price Prediction Using Linear Regression  
**Internship Organisation:** Oasis Infobyte  
**Internship Domain:** Data Analytics  
**Project Level:** Level 2  
**Task Number:** Task 1

---

*End of Project Documentation*
