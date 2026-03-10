from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
import os

def predict_slr_csv(request):
    context = {}
    
    if request.method == 'POST':
        # ACTION 1: User uploads the file
        if 'upload_action' in request.POST and request.FILES.get('csv_file'):
            uploaded_file = request.FILES['csv_file']
            
            # Save the file temporarily to read it across requests
            fs = FileSystemStorage(location='temp_csvs/')
            filename = fs.save(uploaded_file.name, uploaded_file)
            file_path = fs.path(filename)
            
            try:
                df = pd.read_csv(file_path)
                
                # Pass data to the template for the preview and dropdowns
                context['file_path'] = file_path
                context['columns'] = df.columns.tolist()
                
                # Generate HTML table for dataset preview
                context['dataset_preview'] = df.to_html(index=False, border=1, classes='table table-striped')
                
            except Exception as e:
                context['error'] = f"Error reading file: {str(e)}"
                
        # ACTION 2: User selects columns, inputs a value, and requests prediction
        elif 'predict_action' in request.POST:
            file_path = request.POST.get('file_path')
            feature_col = request.POST.get('feature_col') # X
            target_col = request.POST.get('target_col')   # y
            predict_value_str = request.POST.get('predict_value') # specific X input
            
            try:
                # Read the previously uploaded file
                df = pd.read_csv(file_path)
                predict_value = float(predict_value_str)
                
                if feature_col not in df.columns or target_col not in df.columns:
                    context['error'] = f"Columns '{feature_col}' or '{target_col}' not found."
                else:
                    # Prepare 2D arrays for Scikit-Learn
                    X = df[[feature_col]].values
                    y = df[[target_col]].values
                    
                    # Clean missing data using the mean strategy
                    imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
                    X_clean = imputer.fit_transform(X)
                    y_clean = imputer.fit_transform(y)
                    
                    # Train SLR Model
                    model = LinearRegression()
                    model.fit(X_clean, y_clean)
                    
                    # Predict for the specific user input
                    user_input = np.array([[predict_value]])
                    prediction = model.predict(user_input)
                    predicted_y = round(float(prediction.item()), 2)
                    
                    # Keep the original preview visible after hitting predict
                    context['dataset_preview'] = df.to_html(index=False, border=1, classes='table table-striped') 
                    context['columns'] = df.columns.tolist()
                    context['file_path'] = file_path 
                    
                    # Pass the prediction results back to the template
                    context['accuracy'] = round(model.score(X_clean, y_clean) * 100, 2)
                    context['predicted_y'] = predicted_y
                    context['predict_value'] = predict_value
                    context['feature_col'] = feature_col
                    context['target_col'] = target_col
                    
            except ValueError:
                context['error'] = "Please enter a valid numeric value for the prediction."
                # Restore preview context on error so the page doesn't break
                if 'df' in locals():
                    context['dataset_preview'] = df.to_html(index=False, border=1, classes='table table-striped')
                    context['columns'] = df.columns.tolist()
                    context['file_path'] = file_path
            except Exception as e:
                context['error'] = f"Error processing file: {str(e)}"
                
    return render(request, 'index.html', context)