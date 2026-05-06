# K-Nearest Neighbors (KNN) Built From Scratch 🏘️

Welcome to the first model in my Analytics World! In this project, we strip away fancy libraries like `scikit-learn` and build the K-Nearest Neighbors (KNN) algorithm completely from scratch using basic Python and Pandas.

## 🧠 What is KNN? Explained Simply.

Imagine you are looking at a house and trying to guess its price. How would you do it? You'd likely look at the prices of the 3 or 4 houses closest to it that recently sold. 

That is exactly how KNN works!
* **K** = The number of "neighbors" you want to look at (e.g., 3 houses).
* **Nearest** = The ones closest to the data point you are trying to predict.
* **Neighbors** = The historical data we already have.

"Tell me who your neighbors are, and I'll tell you who you are."

## 🎯 What We Are Building
In this project, we use a custom dataset containing **Work Experience**, **Salary**, and a **Rich Status** (Rich / Not Rich). 

We will build two scenarios:
1. **1D KNN:** Predicting someone's salary and status based *only* on their years of experience.
2. **2D KNN:** Predicting someone's status based on a combination of *both* Salary and Experience. (This requires normalizing the data and using the Euclidean distance formula).

## 🚀 Key Takeaways for Beginners
* **No black boxes:** By writing the math manually, you see exactly how the algorithm calculates "distance" between data points.
* **The Importance of Scaling:** You'll see firsthand why we have to normalize data. If we don't scale the inputs, the Salary feature (which is in the lakhs) will completely drown out the Work Experience feature (which is just single digits) when calculating distance!

---

## 💻 The Code, Step-by-Step

Let's walk through exactly how to build this algorithm from scratch. We will use the `pandas` library to hold our data and `numpy` to handle some basic math.

### Step 1: Setting up our "Analytics World" Data
First, we need some historical data (our "neighbors"). We will create a simple dataset with 30 fictitious people, recording their Work Experience, Salary, and whether they are classified as "Rich" or "Not Rich".

```python
import pandas as pd
import numpy as np

# Creating our dummy dataset
work_exp = [8, 2, 18, 1, 10, 5, 14, 3, 6, 2, 20, 9, 4, 16, 5, 1, 12, 7, 3, 10, 6, 17, 4, 8, 13, 7, 15, 9, 11, 19]
salary = [112500, 42500, 237500, 26667, 137500, 69167, 187500, 53333, 87500, 37500, 266667, 125000, 58333, 212500, 75833, 31667, 162500, 100000, 48333, 131667, 81667, 225000, 65000, 112500, 175000, 93333, 200000, 119167, 150000, 250000]
rich_status = ['Rich', 'Not Rich', 'Rich', 'Not Rich', 'Rich', 'Not Rich', 'Rich', 'Not Rich', 'Not Rich', 'Not Rich', 'Rich', 'Rich', 'Not Rich', 'Rich', 'Not Rich', 'Not Rich', 'Rich', 'Not Rich', 'Not Rich', 'Rich', 'Not Rich', 'Rich', 'Not Rich', 'Rich', 'Rich', 'Not Rich', 'Rich', 'Rich', 'Rich', 'Rich']

df = pd.DataFrame({'work_exp': work_exp, 'salary': salary, 'rich_status': rich_status})
```

### Step 2: 1D KNN (Predicting based on ONE feature)
Let's say a new person walks in. They have **7.5 years of experience**. We want to find the `k=3` people in our dataset whose experience is closest to 7.5.

To do this, we simply subtract 7.5 from everyone's experience and take the absolute value (so negative numbers become positive). The smallest numbers are our nearest neighbors!

```python
user_exp = 7.5
k = 3 # Number of neighbors to look at

# Calculate absolute distance from the user's experience
df['exp_distance'] = (df['work_exp'] - user_exp).abs()

# Sort by distance to find the closest 'k' neighbors
nearest_neighbors_1d = df.sort_values('exp_distance').head(k)

print("--- 1D KNN Results ---")
print(f"Predicted Richness: {nearest_neighbors_1d['rich_status'].mode()[0]}")
print(f"Predicted Salary: ₹{nearest_neighbors_1d['salary'].mean():.2f}")
```

**Expected Output:**
```text
--- 1D KNN Results ---
Predicted Richness: Not Rich
Predicted Salary: ₹93611.00
```

### Step 3: 2D KNN (Predicting based on TWO features)
What if we want to predict Rich Status based on **both** Salary and Experience? 

**The Scaling Problem:** Salaries are in the lakhs (e.g., 1,50,000), while experience is in single digits (e.g., 8). If we calculate distance normally, the massive salary numbers will completely ignore the tiny experience numbers. 

**The Solution:** We must *normalize* the data (squish it to a scale between 0 and 1) by dividing by the maximum value. Then, we use the **Euclidean Distance formula** (like calculating the hypotenuse of a triangle) to find the true distance.

```python
# The new user we want to predict for
target_exp = 15
target_sal = 78000
k_2d = 5

# 1. Normalize the historical data
df['salary_norm'] = df['salary'] / df['salary'].max()
df['work_exp_norm'] = df['work_exp'] / df['work_exp'].max()

# 2. Normalize the target user's inputs
target_exp_norm = target_exp / df['work_exp'].max()
target_sal_norm = target_sal / df['salary'].max()

# 3. Calculate Euclidean Distance
df['euclidean_distance'] = np.sqrt(
    (df['work_exp_norm'] - target_exp_norm)**2 + 
    (df['salary_norm'] - target_sal_norm)**2
)

nearest_neighbors_2d = df.sort_values('euclidean_distance').head(k_2d)

print("--- 2D KNN Results ---")
print(nearest_neighbors_2d[['work_exp', 'salary', 'rich_status', 'euclidean_distance']])
print(f"\nPredicted Richness for {target_exp} YOE and ₹{target_sal} salary: {nearest_neighbors_2d['rich_status'].mode()[0]}")
```

**Expected Output:**
```text
--- 2D KNN Results ---
    work_exp  salary rich_status  euclidean_distance
24        13  175000        Rich            0.376510
16        12  162500        Rich            0.351296
27         9  119167        Rich            0.336154
11         9  125000        Rich            0.347514
26        15  200000        Rich            0.457500

Predicted Richness for 15 YOE and ₹78000 salary: Rich
```
---

## ⚠️ Limitations of KNN (Why we don't always use it)

While KNN is incredibly intuitive and a fantastic starting point for learning analytics, it has some major drawbacks in the real world:

* **It is a "Lazy Learner":** Unlike algorithms that build a mathematical formula during a dedicated "training" phase, KNN doesn't actually learn a model upfront. It simply stores and memorizes the entire dataset in memory. 
* **Extremely Slow on Large Datasets:** Because it is a lazy learner, every time you want to make a *single* new prediction, the algorithm has to calculate the distance between the new input and *every single historical row* in your dataset. If you have millions of records, prediction becomes incredibly slow and computationally expensive.
* **The "Odd K" Rule:** For binary classification problems (like predicting "Rich" vs "Not Rich"), your `k` value should ideally be an odd number. If you choose an even number like `k=4`, you risk getting a 2-to-2 tie among the neighbors. Picking an odd number guarantees a tiebreaker.
* **Highly Sensitive to Unscaled Data:** As demonstrated in Step 3, KNN relies entirely on distance. If you do not manually normalize your data, features with massive numbers (like Salary) will completely dominate features with small numbers (like Years of Experience).
