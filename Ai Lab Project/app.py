from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

#model & encoders ko load kiya
model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl") # ditionary h label encoders ki
feature_cols = joblib.load("feature_cols.pkl") # wo list jis mn sary inout coulumns k naam sae hyn

# Homepage
@app.route('/')
def index():
    return render_template('index.html', feature_cols=feature_cols, prediction=None)

# Prediction API
@app.route('/predict', methods=['POST'])  # jab user form submit kry ga then post method use hoga
def predict():
    input_vals = []   # input values collect krna
    for col in feature_cols: #
        val = request.form.get(col)
        if val is None or val == '':  # agar user ne koi value na di ho to backend ko crash hony sy bchata h
            val = 0
        else:
            try:
                val = float(val)
            except:                 #numeric conversion
                val = val
        input_vals.append(val)
    
    input_df = pd.DataFrame([input_vals], columns=feature_cols)  #input ko dataframe mn cnvrt krrna

# enoding for categorical features

    for col in encoders.keys():
        if col in input_df.columns:
            labels = encoders[col]  # labels mn coloumns ki categoriies saved hyn
            val = input_df[col][0]  # user ki input value h
            if val in labels:
                input_df[col] = np.where(labels == val)[0][0]
            else:
                input_df[col] = -1

# model prediction

    prediction = model.predict(input_df)[0]
    prediction = round(prediction, 2)

# show result
    return render_template('index.html', feature_cols=feature_cols, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
