**Localized Rainfall Predictor Model**

This project builds an end-to-end machine learning pipeline to predict whether it will rain tomorrow in a specific region of Australia. Instead of treating weather as a uniform national pattern, this project focuses on localized climate data to maximize predictive accuracy.

About The Dataset
The original source of the data is Australian Government's Bureau of Meteorology and the latest data can be gathered from [http://www.bom.gov.au/climate/dwo/](http://www.bom.gov.au/climate/dwo/?utm_medium=Exinfluencer&utm_source=Exinfluencer&utm_content=000026UJ&utm_term=10006555&utm_id=NA-SkillsNetwork-Channel-SkillsNetworkCoursesIBMDeveloperSkillsNetworkML0101ENSkillsNetwork20718538-2022-01-01).

The dataset you'll use in this project was downloaded from Kaggle at [https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package/](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package?resource=download&select=weatherAUS.csv)  
Column definitions were gathered from [http://www.bom.gov.au/climate/dwo/IDCJDW0000.shtml](http://www.bom.gov.au/climate/dwo/IDCJDW0000.shtml?utm_medium=Exinfluencer&utm_source=Exinfluencer&utm_content=000026UJ&utm_term=10006555&utm_id=NA-SkillsNetwork-Channel-SkillsNetworkCoursesIBMDeveloperSkillsNetworkML0101ENSkillsNetwork20718538-2022-01-01)  

The dataset contains observations of weather metrics for each day from 2008 to 2017, and includes the following fields:


| Field         | Description                                           | Unit            | Type   |
| :------------ | :---------------------------------------------------- | :-------------- | :----- |
| Date          | Date of the Observation in YYYY-MM-DD                 | Date            | object |
| Location      | Location of the Observation                           | Location        | object |
| MinTemp       | Minimum temperature                                   | Celsius         | float  |
| MaxTemp       | Maximum temperature                                   | Celsius         | float  |
| Rainfall      | Amount of rainfall                                    | Millimeters     | float  |
| Evaporation   | Amount of evaporation                                 | Millimeters     | float  |
| Sunshine      | Amount of bright sunshine                             | hours           | float  |
| WindGustDir   | Direction of the strongest gust                       | Compass Points  | object |
| WindGustSpeed | Speed of the strongest gust                           | Kilometers/Hour | object |
| WindDir9am    | Wind direction averaged over 10 minutes prior to 9am  | Compass Points  | object |
| WindDir3pm    | Wind direction averaged over 10 minutes prior to 3pm  | Compass Points  | object |
| WindSpeed9am  | Wind speed averaged over 10 minutes prior to 9am      | Kilometers/Hour | float  |
| WindSpeed3pm  | Wind speed averaged over 10 minutes prior to 3pm      | Kilometers/Hour | float  |
| Humidity9am   | Humidity at 9am                                       | Percent         | float  |
| Humidity3pm   | Humidity at 3pm                                       | Percent         | float  |
| Pressure9am   | Atmospheric pressure reduced to mean sea level at 9am | Hectopascal     | float  |
| Pressure3pm   | Atmospheric pressure reduced to mean sea level at 3pm | Hectopascal     | float  |
| Cloud9am      | Fraction of the sky obscured by cloud at 9am          | Eights          | float  |
| Cloud3pm      | Fraction of the sky obscured by cloud at 3pm          | Eights          | float  |
| Temp9am       | Temperature at 9am                                    | Celsius         | float  |
| Temp3pm       | Temperature at 3pm                                    | Celsius         | float  |


**Installation & Setup**

•	Begin by setting up your environment and installing the required dependencies. 
•	Import the core data science and machine learning libraries: 


**Data Preparation**

**Loading and Cleaning**

The raw dataset contains daily meteorological observations. To establish a clean baseline, we drop rows containing missing values. This ensures our initial model trains on complete records without introducing bias from arbitrary imputation strategies. 

**Data Leakage Considerations**

Predicting tomorrow's weather requires strict validation of the feature space. Target leakage occurs when variables collected after the target event are included in the training data. For example, afternoon metrics like Cloud3pm or Pressure3pm cannot be used to predict tomorrow's rain if the model needs to make a prediction early in the morning. We must explicitly exclude fields that wouldn't be operationally available at the time of prediction.

**Features to Exclude**

•	**RainToday**: High correlation, but can cause over-reliance. 
•	**Evaporation / Sunshine**: Often missing or lagging in real-time reporting loops.
•	**Late-day metrics**: Features recorded at 3 PM are inefficient if the deployment goal is a morning forecast system.

**Geographic and Seasonal Engineering**

**Regional Granularity**

Weather dynamics vary drastically across Australia. A single model trying to generalize across desert, coastal, and tropical zones simultaneously will struggle without massive complexity. To solve this, we narrow our scope to a localized microclimate.

**Location Grouping**

Analysis shows that Watsonia (15 km from Melbourne) and Melbourne Airport (18 km from Melbourne) share highly overlapping weather systems with Melbourne itself. We isolate these three locations to build a dedicated regional model, retaining Location as a categorical feature to catch minor local variances.

**Seasonal Feature Extraction**

Exact calendar dates add unnecessary dimensionality. Instead, weather patterns rely on seasonality. We convert the Date column into a Season category (Spring, Summer, Autumn, Winter) based on Southern Hemisphere months, then discard the original date column.


**Pipeline Architecture**

**Data Splitting**

We split the data into training and validation sets. Because rain events can be imbalanced, we use target stratification to keep the ratio of rain-to-no-rain days identical in both sets.

**Automated Preprocessing**

The pipeline automatically splits features by data type to apply specialized transformers:
•	**Numerical Features:** Scaled using StandardScaler to normalize ranges.
•	**Categorical Features:** Encoded using OneHotEncoder to handle regional and seasonal labels

**Model Training & Optimization**

**Hyperparameter Tuning**

We use grid search cross-validation (GridSearchCV) to test combinations of random forest hyperparameters (such as tree depth and estimator counts), fitting the top-performing configuration to our training data.

**Evaluation & Feature Importance**

After scoring the model on unseen test data, we extract and plot feature importances. This step verifies which meteorological signals (e.g., barometric pressure shifts vs. humidity changes) hold the highest predictive power for regional rainfall. 

**Iterative Next Steps**

A single model architecture is rarely the final stop. Future iterations of this project can expand performance by:
•	Testing alternative algorithms like gradient boosting (XGBoost, LightGBM).
•	Re-introducing missing data through iterative or KNN imputation instead of dropping rows.
•	Utilizing dimensional reduction techniques (PCA) on highly correlated pressure and temperature features.
•	Implementing unsupervised clustering to auto-group microclimates, feeding those cluster IDs directly back into the parameter search grid. 

| RainToday     | If there was at least 1mm of rain today               | Yes/No          | object |
| RainTomorrow  | If there is at least 1mm of rain tomorrow             | Yes/No          | object |
