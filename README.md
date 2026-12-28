# ChurnAI — Sistema Inteligente de Predicción de Abandono de Clientes

Proyecto académico ACA 1 de la Especialización en Inteligencia Artificial — CUN.

## Equipo
- Juan Diego Portela Lozano
- Aris Jerson Lozano Timote
- José Edersson Lozano Timote
- Oscar Javier Martinez Rico
- Arelis Paola Cañas Majul

## ¿Qué contiene este ZIP?
- `notebooks/ACA1_ChurnAI_Notebook.ipynb`: notebook integral, preparado para Google Colab y ejecución local.
- `data/`: dataset IBM Telco Customer Churn incluido en este paquete.
- `app/train.py`: entrenamiento de Regresión Logística, Random Forest y MLP.
- `app/app.py`: aplicación interactiva Streamlit.
- `models/`: modelos serializados existentes; pueden regenerarse desde el notebook o `train.py`.
- `results/`: métricas, gráficos y reportes existentes; deben actualizarse al ejecutar el entrenamiento.
- `poster/`: contenido base del póster.
- `video/`: guion de sustentación.

## Opción 1. Abrir y ejecutar en Google Colab
1. Descargue y descomprima este ZIP en su computador.
2. Entre a [Google Colab](https://colab.research.google.com/).
3. Seleccione **Archivo > Subir notebook** y cargue `notebooks/ACA1_ChurnAI_Notebook.ipynb`.
4. En el panel **Archivos** de Colab, suba el CSV `WA_Fn-UseC_-Telco-Customer-Churn.csv` o la carpeta `data` del proyecto.
5. Ejecute las celdas en orden, desde la primera hasta la última.
6. El notebook busca automáticamente el CSV y crea las carpetas `models/` y `results/` en la raíz del proyecto detectada.

Si Colab no encuentra el dataset, revise que el archivo CSV se haya cargado correctamente en el panel Archivos.

## Opción 2. Ejecutar en computador
Se recomienda Python 3.10–3.12.

```bash
cd Proyecto_ChurnAI
python -m venv .venv
```

Windows:
```powershell
.\.venv\Scripts\Activate.ps1
```

Instale dependencias:
```bash
pip install -r requirements.txt
```

Ejecute el entrenamiento:
```bash
python app/train.py
```

Inicie Streamlit:
```bash
streamlit run app/app.py
```

## Modelos y evaluación
Se comparan:
- Regresión Logística
- Random Forest
- MLP (red neuronal multicapa)

Las métricas incluidas en `results/` son archivos de referencia del paquete y pueden no corresponder a la última ejecución. Para presentar resultados, ejecute nuevamente el notebook o `python app/train.py` y use los valores recién generados.

## Importante
- La predicción es una estimación, no una certeza de abandono.
- No invente métricas ni conclusiones: utilice los resultados reales de la ejecución.
- Los umbrales de riesgo de la aplicación son demostrativos y requieren validación con datos del negocio antes de un uso real.
