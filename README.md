# 🍅 Clasificador de enfermedades en tomate: ResNet50 vs EfficientNetB0

Comparación de dos redes convolucionales preentrenadas para clasificar el estado de un tomate a partir de una fotografía, con análisis de sobreajuste, robustez y explicabilidad.

## 🎯 Objetivo

Clasificar automáticamente un tomate en **8 clases**: sano o con una de siete afecciones (antracnosis, pudrición apical, cara de gato, agrietamiento, tizón tardío, moho y virus del marchitamiento manchado), y decidir qué arquitectura conviene más.

## 📦 Dataset

[Tomato Fruit Disease](https://www.kaggle.com/datasets/sadikmahir/tomato-fruit-disease) (Kaggle): 1.319 imágenes. Hay desbalance natural: tras la limpieza, la razón entre la clase mayoritaria (Healthy_Tomato, 227) y la minoritaria (Spotted_Wilt_Virus, 48) es 4.73.

## 🔄 Pipeline

1. **Detección de duplicados** entre train, val y test (exactos y casi-duplicados, calibrados visualmente) para evitar fuga de datos.
2. **Balanceo** de clases minoritarias con aumento de datos solo en entrenamiento: 724 imágenes sintéticas, de 1.092 a 1.816 imágenes.
3. **Transfer learning con fine-tuning** en una fase: se entrena la cabeza nueva y el último bloque; el resto de la base y las capas `BatchNormalization` quedan congeladas. Se usa *mixed precision*, EarlyStopping y ModelCheckpoint.
4. **Comparación de learning rates** y selección por balanced accuracy en validación (lr = 1e-4 en ambas).
5. **Pruebas de robustez** con ruido gaussiano, baja calidad, zoom e iluminación alterada.
6. **Explicabilidad** con LIME y SHAP, y pruebas causales (solo tomate, solo contexto, encuadre e iluminación).

## 📊 Resultados (prueba original, 54 imágenes)

| Aspecto | ResNet50 | EfficientNetB0 |
|---------|----------|----------------|
| Accuracy | 0.852 | 0.852 |
| Balanced accuracy | 0.720 | 0.768 |
| Precisión macro / F1 macro | 0.746 / 0.708 | 0.839 / 0.787 |
| Validación (balanced acc. / pérdida) | 0.899 / 0.519 | 0.869 / 0.351 |
| Brecha entrenamiento − validación | 0.101 | 0.130 |
| Robustez al ruido (Δ balanced acc.) | −0.201 | −0.117 |
| Robustez a baja calidad | −0.342 | −0.357 |
| Parámetros / ms por imagen | 23.6 M / 82 | 4.06 M / 77 |

**Conclusiones**
- No hay un ganador contundente en exactitud: ambas aciertan 46 de 54 imágenes y los intervalos de confianza se solapan.
- **EfficientNetB0** es preferible por eficiencia y robustez al ruido: rendimiento equivalente con unas 5.8 veces menos parámetros y mejor pérdida de validación.
- Ambas redes **sobreajustan** y son sensibles a imágenes de baja calidad. La iluminación casi no afecta el desempeño.
- El modelo ganador usa el tomate (quitarlo baja la balanced accuracy en 0.46), pero cerca de la mitad de la evidencia viene del contexto.

## ⚠️ Limitaciones

- El test tiene solo 54 imágenes, con clases de 2 a 4 ejemplos: diferencias de pocos puntos son ruido.
- Solo se explicó el modelo ganador.
- Algunas imágenes contienen varios frutos en distinto estado, por lo que el modelo puede mirar uno distinto del anotado.


## 🛠️ Tecnologías

Python · TensorFlow / Keras · ResNet50 · EfficientNetB0 · LIME · SHAP · scikit-learn · pandas · Matplotlib · Google Colab (GPU T4)

## ▶️ Cómo ejecutar

1. Abre `notebooks/tomate_clasificador.ipynb` en [Google Colab](https://colab.research.google.com/) con GPU activada.
2. Ejecuta las celdas en orden. El dataset se descarga con `kagglehub`.
3. Monta tu Google Drive cuando se te pida: ahí se guardan los modelos y los historiales de entrenamiento.

## 👥 Autores

- Ana María Vélez Ramírez
- Juan José Galvis Copete
- Isabella García Gómez

**Universidad del Quindío** · Ingeniería de Sistemas
