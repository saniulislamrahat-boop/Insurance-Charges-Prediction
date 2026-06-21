import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import ElasticNet

df = pd.read_csv("F:\Sani-Ul\machine learning\projectML\insurance.csv",encoding='latin1')

# print(df.head())
df["sex"] = df["sex"].map({"female": 0, "male": 1})
df["smoker"] = df["smoker"].map({"yes": 0, "no": 1})
df["region"] = df["region"].map({"southwest": 0, "southeast": 1,"northwest":3,"northeast":4})


X= df.iloc[:,:-1]

y= df.iloc[:,-1]

# print(X,y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42)


scr = StandardScaler()

x_trains =scr.fit_transform(X_train)
X_tests =scr.transform(X_test)

rig_reg = ElasticNet(max_iter=1000)

patameter = {'alpha':[0.01,0.1,0.5,1,2,3,5,30,40,50,60,70,80,90],
             'l1_ratio' : [.1,.2,0.5,1,2,3,5]}

rig_cv=GridSearchCV(rig_reg,patameter,scoring="neg_mean_squared_error",cv=10)
rig_cv.fit(x_trains,y_train)

rig = rig_cv.predict(X_tests)

score = r2_score(y_test,rig)

print(score)

sns.displot(rig-y_test,kind="kde")


plt.xlabel("Prediction Error (Residuals)")
plt.title("Residual Distribution")
plt.show()


