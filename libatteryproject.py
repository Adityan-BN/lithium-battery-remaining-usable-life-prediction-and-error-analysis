import pandas as pd
import matplotlib.pyplot as mp
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV,train_test_split
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score,root_mean_squared_error
df=pd.read_csv("battery.csv")
print(df.columns)
x=df[['cycle', 'voltage', 'temperature', 'capacity', 'soh']]
y=df['rul']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)


param_grid={
    'n_estimators':[100,200,300],
    'max_depth':[10,20,30],
    'min_samples_split':[2,4,6,8],
    'max_features':[None,1,'sqrt'],
    'bootstrap':[True],
    'min_samples_leaf':[1,2,4]

    }
grid=GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=1,
    )
grid.fit(x_train,y_train)
print("chosen parameters are",grid.best_params_)
print("cross validation r2 score is ",grid.best_score_)
y_pred=grid.predict(x_test)
print("testing r2 score is",r2_score(y_test,y_pred))
print("testing mean absolute error is",mean_absolute_error(y_test,y_pred))
print("testing mean squared error is",mean_squared_error(y_test,y_pred))
print("testing root mean squared error is",root_mean_squared_error(y_test,y_pred))
r=y_test-y_pred

#outliers
a=pd.Series(r,index=x_test.index,name='Residual')
b=pd.Series(y_test,index=x_test.index,name='rul')
c=pd.Series(y_pred,index=x_test.index,name='predicted rul')
q3=a.quantile(0.75)
q1=a.quantile(0.25)
iqr=q3-q1
upper=q3+1.5*iqr
lower=q1-1.5*iqr
f=pd.concat([b,c,a],axis=1)
print("outliers occur in the shown data",f[(f['Residual']<lower)|(f['Residual']>upper)])

mp.figure(figsize=(5,7))
mp.scatter(y_pred,r)
mp.xlabel("rul predicted")
mp.ylabel("residual")
mp.axhline(0,linestyle='--',color='red')
mp.title("rul predicted vs residual")
mp.show()

mp.figure(figsize=(7,9))
mp.scatter(y_pred,y_test)
mp.xlabel("y_pred")
mp.ylabel("y_test")
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
mp.plot([min_val, max_val], [min_val, max_val], linestyle='--', color='red')
mp.title("y_pred vs y_test")
mp.show()

#residual distribution
mp.figure(figsize=(7,5))
mp.hist(f["Residual"],bins=20,edgecolor='black')
mp.xlabel("residual error")
mp.ylabel("count")
mp.title("Residual distribution")
mp.tight_layout()
mp.show()


#importance
importance=pd.Series(grid.best_estimator_.feature_importances_, index=x_test.columns)
print(importance)
mp.figure(figsize=(8, 6))
mp.barh(x_test.columns, importance)
mp.xlabel("Importance")
mp.ylabel("Parameters")
mp.title("Feature Importances")
mp.tight_layout()
mp.show()


