from pathlib import Path
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

ROOT=Path(__file__).resolve().parents[1]
MODELS=ROOT/"models"
st.set_page_config(page_title="ChurnAI | Retención",page_icon="📊",layout="wide")
st.title("📊 ChurnAI — Predicción de abandono")
st.caption("Sistema demostrativo de predicción de churn con modelos clásicos y red neuronal.")
files={
 "Regresión Logística":MODELS/"churn_pipeline_regresión_logística.joblib",
 "Random Forest":MODELS/"churn_pipeline_random_forest.joblib",
 "MLP":MODELS/"churn_pipeline_mlp.joblib"
}
available={k:v for k,v in files.items() if v.exists()}
if not available:
 st.warning("Primero entrene los modelos. En la carpeta raíz ejecute: python app/train.py")
 st.stop()
model_name=st.selectbox("Modelo predictivo",list(available))
model=joblib.load(available[model_name])
st.subheader("Predicción individual")
st.info("Complete los campos. Se usan las variables habituales del dataset Telco Customer Churn.")
with st.form("customer"):
 c1,c2,c3=st.columns(3)
 gender=c1.selectbox("Género",["Female","Male"])
 senior=c1.selectbox("SeniorCitizen",[0,1])
 partner=c1.selectbox("Partner",["Yes","No"])
 dependents=c1.selectbox("Dependents",["Yes","No"])
 tenure=c2.slider("Permanencia (meses)",0,72,12)
 phone=c2.selectbox("PhoneService",["Yes","No"])
 multiple=c2.selectbox("MultipleLines",["No","Yes","No phone service"])
 internet=c2.selectbox("InternetService",["DSL","Fiber optic","No"])
 online=c2.selectbox("OnlineSecurity",["Yes","No","No internet service"])
 backup=c2.selectbox("OnlineBackup",["Yes","No","No internet service"])
 protection=c2.selectbox("DeviceProtection",["Yes","No","No internet service"])
 tech=c3.selectbox("TechSupport",["Yes","No","No internet service"])
 tv=c3.selectbox("StreamingTV",["Yes","No","No internet service"])
 movies=c3.selectbox("StreamingMovies",["Yes","No","No internet service"])
 contract=c3.selectbox("Contract",["Month-to-month","One year","Two year"])
 paperless=c3.selectbox("PaperlessBilling",["Yes","No"])
 payment=c3.selectbox("PaymentMethod",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
 monthly=c3.number_input("MonthlyCharges",min_value=0.0,max_value=2000.0,value=70.0)
 total=c3.number_input("TotalCharges",min_value=0.0,max_value=100000.0,value=float(monthly*tenure))
 submitted=st.form_submit_button("Calcular riesgo")
if submitted:
 row=pd.DataFrame([{"gender":gender,"SeniorCitizen":senior,"Partner":partner,"Dependents":dependents,"tenure":tenure,"PhoneService":phone,"MultipleLines":multiple,"InternetService":internet,"OnlineSecurity":online,"OnlineBackup":backup,"DeviceProtection":protection,"TechSupport":tech,"StreamingTV":tv,"StreamingMovies":movies,"Contract":contract,"PaperlessBilling":paperless,"PaymentMethod":payment,"MonthlyCharges":monthly,"TotalCharges":total}])
 try:
  p=float(model.predict_proba(row)[0,1])
  st.metric("Probabilidad estimada de abandono",f"{p:.1%}")
  risk="Alto" if p>=.60 else "Medio" if p>=.30 else "Bajo"
  st.subheader(f"Nivel de riesgo: {risk}")
  st.write("Recomendación sugerida: " + ("contacto prioritario, revisar satisfacción y ofrecer alternativa de permanencia." if risk=="Alto" else "contacto preventivo y revisión de necesidades." if risk=="Medio" else "seguimiento habitual y acciones de fidelización."))
 except Exception as e: st.error(f"No se pudo predecir. Verifique que el modelo fue entrenado con este dataset. Detalle: {e}")
st.divider()
st.subheader("Predicción masiva desde CSV")
up=st.file_uploader("Cargue un CSV con columnas de características del dataset (sin Churn)",type=["csv"])
if up:
 data=pd.read_csv(up)
 if "customerID" in data.columns: ids=data["customerID"]; data=data.drop(columns=["customerID"])
 else: ids=pd.Series(range(1,len(data)+1),name="registro")
 try:
  probs=model.predict_proba(data)[:,1]
  out=pd.DataFrame({"cliente":ids,"probabilidad_abandono":probs,"riesgo":["Alto" if p>=.6 else "Medio" if p>=.3 else "Bajo" for p in probs]})
  st.dataframe(out,use_container_width=True)
  st.download_button("Descargar resultados CSV",out.to_csv(index=False).encode("utf-8"),"predicciones_churn.csv","text/csv")
 except Exception as e: st.error(f"Columnas incompatibles o datos incompletos: {e}")
metrics=ROOT/"results"/"metricas_modelos.csv"
if metrics.exists():
 st.subheader("Evaluación interactiva de modelos")
 metric_df=pd.read_csv(metrics)

 metric_columns=["accuracy","precision","recall","f1","roc_auc"]
 metric_labels={
  "accuracy":"Accuracy",
  "precision":"Precisión",
  "recall":"Recall",
  "f1":"F1-score",
  "roc_auc":"ROC-AUC"
 }
 metric_colors={
  "accuracy":"#4C78A8",
  "precision":"#F58518",
  "recall":"#54A24B",
  "f1":"#E45756",
  "roc_auc":"#B279A2"
 }

 fig=go.Figure()
 for metric in metric_columns:
  fig.add_trace(go.Bar(
   name=metric_labels[metric],
   x=metric_df["modelo"],
   y=metric_df[metric],
   marker_color=metric_colors[metric],
   customdata=metric_df[["modelo"]].values,
   hovertemplate="<b>%{x}</b><br>"+metric_labels[metric]+": %{y:.2%}<extra></extra>"
  ))

 fig.update_layout(
  title="Comparación interactiva de modelos ChurnAI",
  xaxis_title="Modelo",
  yaxis_title="Puntaje",
  yaxis=dict(range=[0,1],tickformat=".0%"),
  barmode="group",
  legend_title="Métrica",
  hovermode="closest",
  margin=dict(t=65,b=35,l=35,r=20)
 )

 st.caption("Haz clic en cualquiera de las barras para consultar el resultado exacto de ese modelo y esa métrica.")
 chart_event=st.plotly_chart(
  fig,
  use_container_width=True,
  on_select="rerun",
  selection_mode="points",
  key="comparacion_interactiva"
 )

 points=chart_event.selection.points
 if points:
  point=points[0]
  model_selected=str(point.get("x",""))
  curve_index=int(point.get("curve_number",0))
  metric_selected=metric_columns[curve_index] if curve_index < len(metric_columns) else None
  selected_row=metric_df[metric_df["modelo"]==model_selected]

  if not selected_row.empty and metric_selected:
   value=float(selected_row.iloc[0][metric_selected])
   st.markdown("#### Resultado seleccionado")
   a,b,c=st.columns(3)
   a.metric("Modelo",model_selected)
   b.metric("Métrica",metric_labels[metric_selected])
   c.metric("Resultado",f"{value:.2%}")

   explanations={
    "accuracy":"Proporción total de predicciones correctas entre todos los clientes evaluados.",
    "precision":"De los clientes que el modelo predijo como abandono, qué proporción realmente abandonó.",
    "recall":"De todos los clientes que realmente abandonaron, qué proporción logró identificar el modelo.",
    "f1":"Equilibrio entre precisión y recall; combina ambas métricas en un solo valor.",
    "roc_auc":"Capacidad del modelo para distinguir entre clientes que abandonan y clientes que permanecen."
   }
   st.info(explanations[metric_selected])
 else:
  st.info("Selecciona una barra de la gráfica para ver aquí el detalle de su resultado.")

 st.markdown("#### Tabla completa de métricas")
 display_df=metric_df.copy()
 for col in metric_columns:
  display_df[col]=display_df[col].map(lambda x:f"{x:.2%}")
 st.dataframe(display_df,use_container_width=True,hide_index=True)
