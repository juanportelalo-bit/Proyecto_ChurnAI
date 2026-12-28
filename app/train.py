from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS = ROOT / "models"; RESULTS = ROOT / "results"
MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"No se encuentra {DATA}. Descargue el CSV Telco Customer Churn y colóquelo en data/.")
    df = pd.read_csv(DATA)
    if "Churn" not in df.columns:
        raise ValueError("El CSV debe contener la columna objetivo Churn.")
    if "customerID" in df.columns: df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"] = df["Churn"].map({"Yes":1,"No":0}).fillna(df["Churn"]).astype(int)
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    num_pipe = Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())])
    cat_pipe = Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encoder",OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num",num_pipe,numeric),("cat",cat_pipe,categorical)])
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    models={
        "Regresión Logística": LogisticRegression(max_iter=1500,class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=250,random_state=42,class_weight="balanced",n_jobs=-1),
        "MLP": MLPClassifier(hidden_layer_sizes=(64,32),activation="relu",max_iter=350,early_stopping=True,random_state=42)
    }
    rows=[]
    for name, clf in models.items():
        pipe=Pipeline([("prep",prep),("model",clf)])
        pipe.fit(X_train,y_train)
        pred=pipe.predict(X_test); prob=pipe.predict_proba(X_test)[:,1]
        rows.append({"modelo":name,"accuracy":accuracy_score(y_test,pred),"precision":precision_score(y_test,pred,zero_division=0),"recall":recall_score(y_test,pred,zero_division=0),"f1":f1_score(y_test,pred,zero_division=0),"roc_auc":roc_auc_score(y_test,prob)})
        safe=name.lower().replace(" ","_")
        joblib.dump(pipe,MODELS/f"churn_pipeline_{safe}.joblib")
        with open(RESULTS/f"reporte_{safe}.txt","w",encoding="utf-8") as f:
            f.write(f"Modelo: {name}\n\n"+classification_report(y_test,pred,zero_division=0))
            f.write("\nMatriz de confusión:\n"+str(confusion_matrix(y_test,pred)))
    metrics=pd.DataFrame(rows).sort_values("roc_auc",ascending=False)
    metrics.to_csv(RESULTS/"metricas_modelos.csv",index=False)
    ax=metrics.set_index("modelo")[["precision","recall","f1","roc_auc"]].plot(kind="bar",ylim=(0,1),figsize=(10,6))
    ax.set_title("Comparación de modelos ChurnAI"); ax.set_ylabel("Puntaje"); plt.tight_layout()
    plt.savefig(RESULTS/"comparacion_modelos.png",dpi=160)
    print(metrics.to_string(index=False))
    print("\nEntrenamiento terminado. Artefactos en models/ y resultados en results/")

if __name__=="__main__": main()
