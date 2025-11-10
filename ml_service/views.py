import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import graphviz
import time
import os
import joblib
import io
from matplotlib.colors import ListedColormap 
from sklearn.metrics import f1_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import export_graphviz
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.conf import settings

# --- RUTAS DE ARCHIVOS (Se mantienen) ---
DATASET_PATH = os.path.join(settings.BASE_DIR, 'datasets', 'datasets', 'TotalFeatures-ISCXFlowMeter.csv')
MODEL_DIR = os.path.join(settings.BASE_DIR, 'modelos')
RF_MODEL_PATH = os.path.join(MODEL_DIR, 'modelo_random_forest.joblib') 
SCALER_PATH = os.path.join(MODEL_DIR, 'robust_scaler.joblib')
STATIC_IMAGES_DIR = os.path.join(settings.BASE_DIR, 'static', 'images')

# --- VARIABLES GLOBALES (Se mantienen) ---
GLOBAL_DF = None
GLOBAL_CLASS_NAMES = []
MODELO_RF = None
SCALER = None

# --- FUNCIONES AUXILIARES DE PROCESAMIENTO (Se mantienen) ---
def train_val_test_split(df, rstate=42, shuffle=True, stratify=None):
    strat = df[stratify] if stratify else None
    train_set, test_val_set = train_test_split(df, test_size=0.4, random_state=rstate, shuffle=shuffle, stratify=strat)
    strat = test_val_set[stratify] if stratify else None
    val_set, test_set = train_test_split(test_val_set, test_size=0.5, random_state=rstate, shuffle=shuffle, stratify=strat)
    return train_set, val_set, test_set

def remove_labels(df, label_name):
    X = df.drop(label_name, axis=1)
    y = df[label_name].copy()
    return X, y

def get_subset(df, n_samples):
    if n_samples >= len(df):
        return df.copy()

    grouped = df.groupby('calss')
    class_proportions = df['calss'].value_counts(normalize=True)
    subset_list = []

    for class_id, proportion in class_proportions.items():
        group = grouped.get_group(class_id)
        num_to_sample = max(1, int(n_samples * proportion)) 
        num_to_sample = min(num_to_sample, len(group))
        subset_list.append(group.sample(n=num_to_sample, random_state=42))

    subset = pd.concat(subset_list).sample(frac=1, random_state=42).reset_index(drop=True)
    if len(subset) > n_samples:
        subset = subset.head(n_samples)
    return subset

def plot_decision_boundary(reg, X, y, resolution=500):
    if X.shape[1] < 2: return None

    mins = X[:, 0:2].min(axis=0) - 0.5 
    maxs = X[:, 0:2].max(axis=0) + 0.5
    
    x1, x2 = np.meshgrid(
        np.linspace(mins[0], maxs[0], resolution),
        np.linspace(mins[1], maxs[1], resolution)
    )
    
    X_new = np.c_[x1.ravel(), x2.ravel()]
    y_pred = np.round(reg.predict(X_new)).astype(int).reshape(x1.shape)
    
    custom_cmap = ListedColormap(['#fafab0', '#9898ff', '#a0faa0', '#ffc0cb', '#c8c8c8'])
    
    plt.figure(figsize=(10, 5))
    
    max_class = y.max() if y.size > 0 else 0
    levels = np.arange(-0.5, max_class + 1.5, 1) 
    
    plt.contourf(x1, x2, y_pred, levels=levels, alpha=0.3, cmap=custom_cmap)

    plt.scatter(X[:, 0], X[:, 1], c=y, s=20, edgecolor='k', cmap=custom_cmap)
    
    plt.xlabel('min_flowpktl')
    plt.ylabel('flow_fin')
    plt.title('Límite de Decisión (RandomForest Regressor)')
    
    timestamp = int(time.time())
    boundary_file = f"boundary_{timestamp}.png"
    full_path = os.path.join(STATIC_IMAGES_DIR, boundary_file)
    
    try:
        plt.savefig(full_path, bbox_inches='tight', dpi=150, facecolor='white')
        plt.close()
        return settings.STATIC_URL + 'images/' + boundary_file
    except Exception as e:
        print(f"Error CRÍTICO al guardar boundary image: {e}")
        plt.close()
        return None

def load_initial_data():
    global GLOBAL_DF, GLOBAL_CLASS_NAMES, MODELO_RF, SCALER
    try:
        df_raw = pd.read_csv(DATASET_PATH)
        X = df_raw.copy()
        X['calss'], class_names = X['calss'].factorize()
        GLOBAL_CLASS_NAMES = [str(c) for c in class_names]
        
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        X.dropna(inplace=True)
        
        GLOBAL_DF = X
        
        if not os.path.exists(STATIC_IMAGES_DIR):
            os.makedirs(STATIC_IMAGES_DIR)
    except Exception as e:
        print(f"ERROR durante la inicialización. Revisa DATASET_PATH o permisos: {e}")
        GLOBAL_DF = pd.DataFrame()

load_initial_data()

# --- VISTA DE LA API (Modificada para incluir Muestra de Datos) ---
class TrainModelView(APIView):
    def post(self, request, *args, **kwargs):
        if GLOBAL_DF.empty:
            return Response({"error": "Dataset no cargado. Revisa la ruta del CSV."},
                            status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        tree_image_url = None
        boundary_image_url = None
        
        try:
            training_percentage = int(request.data.get("training_percentage", 10)) 
            tree_index = int(request.data.get("tree_index", 0))
            tree_depth = int(request.data.get("tree_depth", 4)) 
            # NUEVO: Número de filas a visualizar
            num_data_view = int(request.data.get("num_data_view", 10)) 
            num_data_view = max(1, min(num_data_view, 100)) # Limitar a 1-100 para evitar sobrecarga

            # 1. Determinar el tamaño del subconjunto
            total_data = len(GLOBAL_DF)
            safe_percentage = max(1, min(training_percentage, 100)) 
            num_datos = int(total_data * (safe_percentage / 100))
            num_datos = max(100, num_datos) 

            # 2. Obtener el subconjunto de datos
            df_subset = get_subset(GLOBAL_DF, num_datos)
            
            # 3. Dividir el subconjunto para entrenamiento y validación
            train_set, val_set, _ = train_val_test_split(df_subset, stratify='calss')
            X_train, y_train = remove_labels(train_set, 'calss')
            X_val, y_val = remove_labels(val_set, 'calss')

            # 4. Escalar y Reentrenar el modelo (para obtener métricas precisas)
            scaler = RobustScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)

            rf_model_new = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf_model_new.fit(X_train_scaled, y_train)

            # 5. Cálculo de Métricas
            y_val_pred_rf = rf_model_new.predict(X_val_scaled)
            y_val_pred_rf_int = np.round(y_val_pred_rf).astype(int) 
            valid_labels = np.unique(y_val)
            y_val_pred_rf_int = np.clip(y_val_pred_rf_int, valid_labels.min(), valid_labels.max())
            
            f1 = f1_score(y_val, y_val_pred_rf_int, average='weighted', zero_division=0)
            accuracy = accuracy_score(y_val, y_val_pred_rf_int)

            # 6. Generación de Gráficos (Se mantiene la lógica con rf_model_new)
            timestamp = int(time.time())
            
            # ... (Lógica para generar tree_image_url y boundary_image_url) ...
            try:
                # Árbol de Decisión
                tree_index = max(0, min(tree_index, len(rf_model_new.estimators_)-1))
                displayed_tree_index = tree_index
                selected_tree = rf_model_new.estimators_[tree_index]
                feature_names = X_train.columns.tolist() 
                dot_data = export_graphviz(selected_tree, out_file=None,
                                           feature_names=feature_names,
                                           class_names=GLOBAL_CLASS_NAMES,
                                           filled=True, rounded=True,
                                           special_characters=True,
                                           max_depth=tree_depth)
                graph = graphviz.Source(dot_data)
                tree_filename = f"tree_{timestamp}"
                graph.render(filename=os.path.join(STATIC_IMAGES_DIR, tree_filename),
                             format='png', cleanup=True)
                tree_image_url = settings.STATIC_URL + 'images/' + tree_filename + '.png'
            except Exception as e:
                print(f"Error generando gráfico del árbol: {e}")
                tree_image_url = None
                displayed_tree_index = "N/A"

            try:
                # Límite de Decisión
                X_reduced_df = df_subset[['min_flowpktl', 'flow_fin']]
                y_reduced = df_subset['calss']
                reg_tree = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
                reg_tree.fit(X_reduced_df, y_reduced)
                boundary_image_url = plot_decision_boundary(reg_tree, X_reduced_df.values, y_reduced.values)
            except Exception as e:
                print(f"Error CRÍTICO generando límite de decisión: {e}")
                boundary_image_url = None

            # 7. NUEVO: Preparar la muestra de datos para la tabla
            # Tomamos las primeras 'num_data_view' filas del df_subset, que contiene los datos usados.
            data_sample_df = df_subset.head(num_data_view)
            
            # Convertir a formato JSON, usando 'records' para obtener una lista de diccionarios
            # Esto es lo que el JavaScript necesita para construir la tabla.
            data_sample_json = data_sample_df.to_dict('records')

            # 8. Devolver la respuesta
            return Response({
                "f1_score": round(f1, 4),
                "accuracy": round(accuracy, 4),
                "num_datos_usados": len(df_subset),
                "training_percentage": safe_percentage,
                "tree_index": displayed_tree_index,
                "tree_image_url": tree_image_url,
                "boundary_image_url": boundary_image_url,
                "data_sample": data_sample_json # NUEVO: Enviamos la muestra de datos
            }, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": f"Error interno durante el procesamiento: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)