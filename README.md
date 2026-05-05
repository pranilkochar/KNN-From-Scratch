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
In this notebook, we use a custom dataset containing **Work Experience**, **Salary**, and a **Rich Status** (Rich / Not Rich). 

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
