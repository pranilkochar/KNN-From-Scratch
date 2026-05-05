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

## 🛠️ How to Use This
1. Clone this repository.
2. Open `knn_from_scratch.ipynb` in Jupyter Notebook, VS Code, or Google Colab.
3. Run the cells step-by-step to see how the logic unfolds. Try changing the target user's inputs or the `k` value to see how the prediction changes!
