import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

x = np.array([[600], [800], [1000], [1200]])
y = np.array([25, 32, 40, 48])

model = LogisticRegression().fit(x, y)

print("Predicted marks:", model.predict([[9]]))

plt.scatter(x, y)
plt.plot(x, model.predict(x), color="red")
plt.show()
