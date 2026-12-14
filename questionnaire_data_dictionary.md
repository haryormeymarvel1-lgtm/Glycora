# DIABETES PREDICTION SYSTEM
# QUESTIONNAIRE DATA DICTIONARY

## 1. HEALTH HISTORY

| Feature | Questionnaire Information |
|---|---|
| HighBP | Has a healthcare professional ever told you that you have high blood pressure? |
| HighChol | Has a healthcare professional ever told you that your blood cholesterol is high? |
| CholCheck | When was your last blood cholesterol check? |
| Stroke | Have you ever been told that you had a stroke? |
| HeartDiseaseorAttack | Have you ever been told that you had coronary heart disease or a heart attack? |

## 2. LIFESTYLE AND HEALTH BEHAVIOUR

| Feature | Questionnaire Information |
|---|---|
| Smoker | Have you smoked at least 100 cigarettes in your lifetime? |
| PhysActivity | Have you participated in physical activities or exercise during the past 30 days, excluding your regular job? |
| Fruits | How frequently do you consume fruit? |
| Veggies | How frequently do you consume vegetables? |
| HvyAlcoholConsump | Questions about alcohol consumption frequency and quantity. |

## 3. GENERAL HEALTH

| Feature | Questionnaire Information |
|---|---|
| BMI | Calculated using self-reported height and weight. |
| GenHlth | How would you rate your general health? |
| MentHlth | During the past 30 days, how many days was your mental health not good? |
| PhysHlth | During the past 30 days, how many days was your physical health not good? |
| DiffWalk | Do you have serious difficulty walking or climbing stairs? |

## 4. HEALTHCARE ACCESS

| Feature | Questionnaire Information |
|---|---|
| AnyHealthcare | Do you have any kind of healthcare coverage? |
| NoDocbcCost | During the past 12 months, was there a time you needed to see a doctor but could not because of cost? |

## 5. DEMOGRAPHIC INFORMATION

| Feature | Questionnaire Information |
|---|---|
| Sex | Respondent's sex. |
| Age | Respondent's age, converted into age categories. |
| Education | Highest grade or year of school completed. |
| Income | Annual household income category. |

## 6. TARGET VARIABLE

Diabetes_binary

0 = No diabetes
1 = Prediabetes or diabetes

IMPORTANT:
The target variable is used during model training.
It must NOT be included as an input question
when a user is making a prediction.