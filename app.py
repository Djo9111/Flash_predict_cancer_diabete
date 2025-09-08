from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Charger les modèles sauvegardés
knn_cancer_model = pickle.load(open('knn_cancer_model.pkl', 'rb'))
nb_cancer_model = pickle.load(open('nb_cancer_model.pkl', 'rb'))
knn_diabetes_model = pickle.load(open('knn_diabetes_model.pkl', 'rb'))
nb_diabetes_model = pickle.load(open('nb_diabetes_model.pkl', 'rb'))

# Charger les scalers sauvegardés
scaler_cancer = pickle.load(open('scaler_cancer.pkl', 'rb'))
scaler_diabetes = pickle.load(open('scaler_diabetes.pkl', 'rb'))

# Route d'accueil
@app.route('/')
def home():
    return render_template('index.html')

# Route pour prédire le cancer du sein
@app.route('/predict_cancer', methods=['GET', 'POST'])
def predict_cancer():
    if request.method == 'POST':
        model_type = request.form['model_type']
        features = [
            float(request.form['radius_mean']),
            float(request.form['texture_mean']),
            float(request.form['perimeter_mean']),
            float(request.form['area_mean']),
            float(request.form['smoothness_mean']),
            float(request.form['compactness_mean']),
            float(request.form['concavity_mean']),
            float(request.form['concave_points_mean']),
            float(request.form['symmetry_mean']),
            float(request.form['fractal_dimension_mean']),
            float(request.form['radius_se']),
            float(request.form['texture_se']),
            float(request.form['perimeter_se']),
            float(request.form['area_se']),
            float(request.form['smoothness_se']),
            float(request.form['compactness_se']),
            float(request.form['concavity_se']),
            float(request.form['concave_points_se']),
            float(request.form['symmetry_se']),
            float(request.form['fractal_dimension_se']),
            float(request.form['radius_worst']),
            float(request.form['texture_worst']),
            float(request.form['perimeter_worst']),
            float(request.form['area_worst']),
            float(request.form['smoothness_worst']),
            float(request.form['compactness_worst']),
            float(request.form['concavity_worst']),
            float(request.form['concave_points_worst']),
            float(request.form['symmetry_worst']),
            float(request.form['fractal_dimension_worst']),
        ]
    elif request.method == 'GET':
        model_type = request.args.get('model_type')
        features = [
            float(request.args.get('radius_mean')),
            float(request.args.get('texture_mean')),
            float(request.args.get('perimeter_mean')),
            float(request.args.get('area_mean')),
            float(request.args.get('smoothness_mean')),
            float(request.args.get('compactness_mean')),
            float(request.args.get('concavity_mean')),
            float(request.args.get('concave_points_mean')),
            float(request.args.get('symmetry_mean')),
            float(request.args.get('fractal_dimension_mean')),
            float(request.args.get('radius_se')),
            float(request.args.get('texture_se')),
            float(request.args.get('perimeter_se')),
            float(request.args.get('area_se')),
            float(request.args.get('smoothness_se')),
            float(request.args.get('compactness_se')),
            float(request.args.get('concavity_se')),
            float(request.args.get('concave_points_se')),
            float(request.args.get('symmetry_se')),
            float(request.args.get('fractal_dimension_se')),
            float(request.args.get('radius_worst')),
            float(request.args.get('texture_worst')),
            float(request.args.get('perimeter_worst')),
            float(request.args.get('area_worst')),
            float(request.args.get('smoothness_worst')),
            float(request.args.get('compactness_worst')),
            float(request.args.get('concavity_worst')),
            float(request.args.get('concave_points_worst')),
            float(request.args.get('symmetry_worst')),
            float(request.args.get('fractal_dimension_worst')),
        ]

    # Normalisation des données d'entrée
    features_scaled = scaler_cancer.transform([features])

    if model_type == 'KNN':
        prediction = knn_cancer_model.predict(features_scaled)
    else:
        prediction = nb_cancer_model.predict(features_scaled)

    result = 'Malignant (Cancer)' if prediction[0] == 1 else 'Benign (Non-cancer)'
    return render_template('result.html', result=result, prediction_type='Cancer du sein')

# Route pour prédire le diabète
@app.route('/predict_diabetes', methods=['GET', 'POST'])
def predict_diabetes():
    if request.method == 'POST':
        model_type = request.form['model_type']
        features = [
            float(request.form['pregnancies']),
            float(request.form['glucose']),
            float(request.form['blood_pressure']),
            float(request.form['skin_thickness']),
            float(request.form['insulin']),
            float(request.form['bmi']),
            float(request.form['diabetes_pedigree_function']),
            float(request.form['age']),
        ]
    elif request.method == 'GET':
        model_type = request.args.get('model_type')
        features = [
            float(request.args.get('pregnancies')),
            float(request.args.get('glucose')),
            float(request.args.get('blood_pressure')),
            float(request.args.get('skin_thickness')),
            float(request.args.get('insulin')),
            float(request.args.get('bmi')),
            float(request.args.get('diabetes_pedigree_function')),
            float(request.args.get('age')),
        ]

    # Normalisation des données d'entrée
    features_scaled = scaler_diabetes.transform([features])

    if model_type == 'KNN':
        prediction = knn_diabetes_model.predict(features_scaled)
    else:
        prediction = nb_diabetes_model.predict(features_scaled)

    result = 'Diabetic' if prediction[0] == 1 else 'Non-diabetic'
    return render_template('result.html', result=result, prediction_type='Diabète')

if __name__ == '__main__':
    app.run(debug=True)
